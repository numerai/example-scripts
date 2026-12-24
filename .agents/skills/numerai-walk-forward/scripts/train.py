"""Classic walk-forward trainer. Run with the hosted Python and locked dependencies."""

import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Isolated Python (-I) omits the script directory. Import only our bundled siblings.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from parquet_ranges import DownloadError, RefreshURL
from training_data import digest, prepare, read_urls, save

FIRST_WINDOW = 3
FIRST_TREES = 300
TREES_PER_CHUNK = 50
PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": 5,
    "colsample_bytree": 0.5,
    "seed": 42,
    "verbose": -1,
    "deterministic": True,
    "force_col_wise": True,
}


def score(frame, features, booster, last_date, horizon):
    cutoff = last_date + pd.offsets.BDay(horizon)
    unseen = frame[frame.date > cutoff]
    scores = {}
    if not unseen.empty:
        pred = booster.predict(unseen[features])
        for date, rows in unseen.assign(pred=pred).groupby("date"):
            if rows.pred.nunique() > 1 and rows.target.nunique() > 1:
                scores[date.date().isoformat()] = rows.pred.rank().corr(
                    rows.target.rank()
                )
    return scores


def frames(paths, start, starts):
    """Move only a split boundary date forward. Never fit a partial date."""
    carry = None
    for i in range(start, len(paths)):
        frame = pq.read_table(paths[i]).to_pandas()
        frame["date"] = pd.to_datetime(frame.date)
        if frame.date.isna().any():
            raise ValueError("Missing training date")
        if carry is not None:
            frame = pd.concat([carry, frame], ignore_index=True)
            carry = None
        if i + 1 < len(paths):
            next_date = (
                pd.Timestamp(starts[i + 1])
                if starts[i + 1]
                else pd.Timestamp(
                    pq.read_table(paths[i + 1], columns=["date"])["date"]
                    .to_pandas()
                    .min()
                )
            )
            if frame.date.max() > next_date:
                raise ValueError("Groups overlap out of order")
            if frame.date.max() == next_date:
                carry = frame[frame.date == next_date]
                frame = frame[frame.date < next_date]
        yield i + 1, frame.dropna(subset=["target"])


def checkpoint(folder, n):
    return folder / f"fit-{n}.json"


def reopen(folder, settings, paths):
    current = folder / "checkpoint.json"
    if not current.exists():
        return None, [], None
    state = json.loads(current.read_text())
    n = state["completed"]
    if not FIRST_WINDOW <= n <= len(paths) or state["settings"] != settings:
        raise ValueError("Incompatible checkpoint. Preserve it and train separately.")
    if state != json.loads(checkpoint(folder, n).read_text()):
        raise ValueError("Checkpoint does not match its saved fit")
    # Wait for verification of earlier groups before using the saved model.
    _ = paths[n - 1]
    history = state["history"]
    if [h["group"] for h in history] != list(range(FIRST_WINDOW, n + 1)):
        raise ValueError("Incomplete checkpoint history")
    dates = [day for h in history for day in h["scores"]]
    if dates != sorted(set(dates)) or any(
        h["count"] != len(h["scores"]) for h in history
    ):
        raise ValueError("Invalid dated scores")
    model = folder / f"model-{n}.txt"
    if digest(model) != state["sha256"]:
        raise ValueError("Model differs from checkpoint")
    booster = lgb.Booster(model_file=str(model))
    if (
        booster.feature_name() != settings["features"]
        or booster.num_trees() != state["trees"]
    ):
        raise ValueError("Model features or tree count changed")
    return booster, history, pd.Timestamp(history[-1]["last_fit"])


def train(folder, settings, paths, *, report_progress=False, emit=None):
    def ready():
        if report_progress:
            print("data.ready", file=sys.stderr, flush=True)
        if emit:
            emit("fit_ready")

    folder.mkdir(parents=True, exist_ok=True)
    features = settings["features"]
    booster, history, last_date = reopen(folder, settings, paths)
    done = history[-1]["group"] if history else 0
    # A verified checkpoint already proves the first window was usable.
    if done:
        ready()
    if done == len(paths):
        return booster, history
    first = []
    # Reconstruct a split boundary on resume by reading the preceding group too.
    for n, frame in frames(paths, max(0, done - 1), settings["starts"]):
        if n <= done:
            continue
        if booster is None:
            first.append(frame)
            if n < FIRST_WINDOW:
                continue
            frame = pd.concat(first, ignore_index=True)
            first.clear()
        if frame.empty:
            raise ValueError(f"No labeled rows in fit {n}")
        # The first fit can start while later groups are still downloading.
        if booster is None:
            ready()
        daily = (
            {}
            if booster is None
            else score(frame, features, booster, last_date, settings["horizon"])
        )
        rounds = FIRST_TREES if booster is None else TREES_PER_CHUNK
        # Always pass the complete parameters, even for a freshly loaded booster.
        booster = lgb.train(
            PARAMS,
            lgb.Dataset(frame[features], frame.target),
            rounds,
            init_model=booster,
        )
        last_date = frame.date.max()
        count = len(daily)
        total = sum(daily.values())
        history.append(
            dict(
                group=n,
                last_fit=last_date.isoformat(),
                scores=daily,
                count=count,
                total=total,
                mean=total / count if count else None,
                first_score=min(daily, default=None),
                last_score=max(daily, default=None),
            )
        )
        model = folder / f"model-{n}.txt"
        temp = model.with_suffix(".tmp")
        booster.save_model(str(temp))
        temp.replace(model)
        state = dict(
            completed=n,
            settings=settings,
            history=history,
            model=model.name,
            sha256=digest(model),
            trees=booster.num_trees(),
        )
        save(checkpoint(folder, n), state)
        save(folder / "checkpoint.json", state)
        # Only publish durable progress from the real fit, never from the
        # recovery replay. Downloads and training overlap on the first run.
        if report_progress and (n == FIRST_WINDOW or n % 5 == 0 or n == len(paths)):
            print(
                f"Trained on {n} of {len(paths)} batches.",
                file=sys.stderr,
                flush=True,
            )
    return reopen(folder, settings, paths)[:2]


def verify(folder, settings, paths, booster, history):
    # Leave at least one scored fit after the first resumed fit when possible.
    last = max((h["group"] for h in history if h["count"]), default=0)
    if last <= FIRST_WINDOW:
        raise ValueError(
            "No out-of-sample scores. Check the horizon and training dates."
        )
    split = max(FIRST_WINDOW, min(len(paths) // 2, last - 2))
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        dest = Path(tmp)
        for path in (checkpoint(folder, split), folder / f"model-{split}.txt"):
            (dest / path.name).write_bytes(path.read_bytes())
        (dest / "checkpoint.json").write_bytes(checkpoint(folder, split).read_bytes())
        resumed, scores = train(dest, settings, paths)
        probe = pq.read_table(paths[-1], columns=settings["features"]).to_pandas()
        if (
            scores != history
            or resumed.num_trees() != booster.num_trees()
            or not np.array_equal(booster.predict(probe), resumed.predict(probe))
        ):
            raise ValueError("Resume changed dated scores or predictions")
        before = (dest / "checkpoint.json").read_bytes()
        train(dest, settings, paths)
        if before != (dest / "checkpoint.json").read_bytes():
            raise ValueError("Completed checkpoint changed on restart")
    return split


def run(workspace, source, urls, *, emit=None):
    folder = workspace / "walk-forward"
    cache = folder / "data"
    models = folder / "model"
    groups = prepare(cache, source, urls)
    first = next(groups)
    manifest = json.loads((cache / "manifest.json").read_text())
    layout = manifest["layout"]
    count = len(layout["rows"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        # One worker consumes groups in order. Each fit waits only for the inputs it needs.
        def advance(previous):
            if previous is not None:
                previous.result()  # Propagate the first download error to later groups.
            return next(groups)

        pending = []
        for _ in range(count - 1):
            pending.append(pool.submit(advance, pending[-1] if pending else None))

        class Groups:
            def __len__(self):
                return count

            def __getitem__(self, index):
                return first if index == 0 else pending[index - 1].result()

        settings = dict(
            source=source,
            starts=layout["starts"],
            features=layout["features"],
            target="target",
            horizon=manifest["horizon"],
            match=manifest["match"],
            params=PARAMS,
            preprocessing="ordered numeric columns, native missing values",
            first_trees=FIRST_TREES,
            trees_per_chunk=TREES_PER_CHUNK,
            first_window=FIRST_WINDOW,
            lightgbm=lgb.__version__,
        )
        try:
            booster, history = train(
                models, settings, Groups(), report_progress=True, emit=emit
            )
        finally:
            for task in pending:
                task.cancel()
    paths = [first, *(task.result() for task in pending)]
    evidence = models / "recovery.json"
    identity = digest(models / "checkpoint.json")
    previous = json.loads(evidence.read_text()) if evidence.exists() else {}
    if previous.get("checkpoint") == identity:
        split = previous["verified_from"]
    else:
        split = verify(models, settings, paths, booster, history)
        save(evidence, dict(checkpoint=identity, verified_from=split))
    count = sum(h["count"] for h in history)
    result = dict(
        model=str(models / f"model-{len(paths)}.txt"),
        checkpoint=str(models / "checkpoint.json"),
        groups=len(paths),
        trees=booster.num_trees(),
        scored_dates=count,
        score=sum(h["total"] for h in history) / count,
        verified_from=split,
    )
    if emit and type(split) is int and FIRST_WINDOW <= split < len(paths):
        emit("training_verified")
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'Example: python -IB "$skill/scripts/train.py" --workspace "$workspace" '
            "--version 6.0 --features v6.0/features.json --train v6.0/train.parquet --json\n\n"
            "Exit codes: 0 verified, 1 training or cache failure, 2 invalid arguments or input,\n"
            "3 missing or expired URL, 4 download failure."
        ),
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        required=True,
        help="Directory for the cache and model",
    )
    parser.add_argument("--version", required=True, help="Hosted dataVersion")
    for key in ("features", "train"):
        parser.add_argument(
            "--" + key, required=True, help=f"Exact hosted files.{key} filename"
        )
    parser.add_argument(
        "--urls-stdin",
        action="store_true",
        help=(
            "Use a quoted heredoc with one HTTPS URL per line in either order. "
            "End with EOF or a blank line. Legacy JSON objects still work with EOF."
        ),
    )
    parser.add_argument(
        "--json", action="store_true", help="Write compact JSON to stdout"
    )
    if any("://" in arg for arg in sys.argv[1:]):
        parser.error("Keep dataset URLs out of arguments. Use --urls-stdin.")
    args = parser.parse_args()
    source = dict(version=args.version, features=args.features, train=args.train)
    if any("?" in v or ":" in v or "#" in v for v in source.values()):
        parser.error("Use hosted filenames only. Supply signed URLs via stdin.")
    terminal = args.urls_stdin and sys.stdin.isatty()
    if terminal:
        import termios

        if termios.tcgetattr(sys.stdin)[3] & termios.ECHO:
            parser.error("Input is visible. Use a quoted heredoc or non-echoing stdin.")
        print(
            "Private input ready. End the last URL with two newlines.",
            file=sys.stderr,
            flush=True,
        )
    try:
        urls = read_urls(sys.stdin, source) if args.urls_stdin else {}
    except UnicodeError:
        parser.error("Use intact HTTPS URLs with percent-encoded special characters.")
    except ValueError as exc:
        parser.error(str(exc))
    if terminal:
        print("Input accepted.", file=sys.stderr, flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from _numerai_milestones import reporter
    except ImportError:
        emit = None  # Standalone script without the optional adapter.
    else:
        emit = reporter(args.workspace)
    try:
        result = run(args.workspace.resolve(), source, urls, emit=emit)
    except RefreshURL as exc:
        fields = ", ".join(f"files.{name}" for name in str(exc).split(","))
        print(
            "Restart with --urls-stdin using a quoted heredoc or non-echoing stdin. "
            f"Request dataset URL for {exc} only through MCP graphql_query now. "
            "Call query($f: String!) { dataset(filename: $f) } once per missing "
            f"file using the exact filename from get_model_environment ({fields}) "
            "as f. Pass links directly to the trainer without displaying or saving them.",
            file=sys.stderr,
        )
        return 3
    except DownloadError as exc:
        print(exc, file=sys.stderr)
        return 4
    except Exception as exc:
        detail = (
            str(exc)
            if isinstance(exc, (ValueError, OSError, lgb.basic.LightGBMError))
            else "Check the environment and training inputs"
        )
        print(
            f"{type(exc).__name__}: {detail}"
            if "://" not in detail
            else "Invalid training input",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, separators=(",", ":")) if args.json else result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

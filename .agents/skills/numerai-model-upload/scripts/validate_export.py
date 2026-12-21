"""Test your own trusted pickle offline. Loading a pickle executes its code.

Use macOS or Linux and the hosted Python with the locked numpy, pandas,
pyarrow, cloudpickle and model dependencies. No upload is performed.
"""

import argparse
import hashlib
import inspect
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SECONDS = 600
MEMORY_MB = 4000


class BudgetExceeded(ValueError):
    """The export exceeded a hosted time or memory limit."""


def validate(predict, live, benchmarks):
    import numpy as np
    import pandas as pd

    params = list(inspect.signature(predict).parameters.values())
    if len(params) not in (1, 2) or any(
        p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params
    ):
        raise ValueError(
            "Use one or two positional inputs. Capture model and features in a closure."
        )
    if live.empty or not live.index.is_unique:
        raise ValueError("Expected nonempty live data with a unique index.")
    expected = live.index.copy(deep=True)
    out = predict(live, benchmarks) if len(params) == 2 else predict(live)
    if not isinstance(out, pd.DataFrame) or list(out.columns) != ["prediction"]:
        raise ValueError("Return a DataFrame with exactly one column named prediction.")
    if not out.index.equals(expected):
        raise ValueError("Preserve every live index value in the original order.")
    series = out["prediction"]
    if series.dtype.kind not in "iuf" or series.isna().any():
        raise ValueError("Return real numeric predictions without missing values.")
    if not np.isfinite(series).all() or not series.between(0, 1).all():
        raise ValueError("Predictions must be finite and within [0, 1].")
    return len(out)


def summary(predictions, elapsed_seconds, peak_memory_mb):
    return f"{predictions} predictions, {elapsed_seconds:.2f} s, {peak_memory_mb:.1f} MB peak"


def check(model, live, benchmarks):
    start = time.monotonic()
    import resource

    import pandas as pd

    # Identify the exact bytes tested, even if the file changes during validation.
    payload = Path(model).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    predict = pickle.loads(payload)
    del payload
    rows = validate(predict, pd.read_parquet(live), pd.read_parquet(benchmarks))
    seconds = time.monotonic() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mb = rss * (1 if sys.platform == "darwin" else 1024) / 1_000_000
    if seconds >= SECONDS or mb >= MEMORY_MB:
        raise BudgetExceeded(
            f"{summary(rows, seconds, mb)}. Stay below {SECONDS} s and {MEMORY_MB} MB."
        )
    return {
        "predictions": rows,
        "elapsed_seconds": seconds,
        "peak_memory_mb": mb,
        "sha256": digest,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Example from the skill directory
  python -IB scripts/validate_export.py /path/to/model.pkl /path/to/live.parquet /path/to/live_benchmark_models.parquet --json

Exit codes
  0  Export passed
  1  Reload, prediction or worker failed
  2  Invalid arguments or unsupported platform
  3  Input file missing or inaccessible
  4  Time or peak memory limit reached
""",
    )
    parser.add_argument("model", type=Path, help="Trusted local predict pickle")
    parser.add_argument("live", type=Path, help="Live features Parquet")
    parser.add_argument("benchmarks", type=Path, help="Live benchmark models Parquet")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Include the SHA-256 of the tested pickle in the JSON result.",
    )
    args = parser.parse_args()
    if sys.platform not in ("darwin", "linux"):
        parser.error("Peak memory checks currently support macOS and Linux.")
    paths = []
    for path in (args.model, args.live, args.benchmarks):
        if not path.is_file() or not os.access(path, os.R_OK):
            print(
                f"Expected a readable file at {path}. Check the input path.",
                file=sys.stderr,
            )
            sys.exit(3)
        paths.append(str(path.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from _numerai_milestones import reporter
    except ImportError:
        emit = None  # Standalone script without the optional adapter.
    else:
        emit = reporter(args.model)
    # The worker loads the pickle and has no role in reporting progress.
    worker_env = os.environ.copy()
    for name in tuple(worker_env):
        if name == "NUMERAI_MCP_AUTH" or name.startswith("NUMERAI_MCP_AUTH_"):
            del worker_env[name]
    # An empty working directory catches imports and file reads relative to the clone.
    with tempfile.TemporaryDirectory() as temp:
        cmd = [sys.executable, "-IB", str(Path(__file__).resolve()), "--check", *paths]
        try:
            result = subprocess.run(
                cmd,
                cwd=temp,
                env=worker_env,
                timeout=SECONDS,
                stdout=subprocess.PIPE,
                text=True,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise BudgetExceeded(f"Export timed out after {SECONDS} seconds.") from None
    if result.returncode in (1, 4):
        sys.exit(result.returncode)
    if result.returncode or not result.stdout:
        sys.exit(
            f"Export worker returned no valid result (status {result.returncode})."
        )
    metrics = json.loads(result.stdout)
    if emit and metrics.get("predictions", 0) > 0 and metrics.get("sha256"):
        emit("export_test_passed", metrics["sha256"])
    if args.json:
        print(json.dumps({"ok": True, **metrics}))
    else:
        metrics.pop("sha256")
        print(f"Export passed: {summary(**metrics)}.")


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["--check"] and sys.flags.isolated:
            # Keep model output, including native library prints, off the result pipe.
            with os.fdopen(os.dup(1), "w") as output:
                os.dup2(2, 1)
                json.dump(check(*sys.argv[2:]), output)
        else:
            main()
    except BudgetExceeded as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        sys.exit(4)
    except Exception as exc:
        raise SystemExit(f"Export failed ({type(exc).__name__}): {exc}") from exc

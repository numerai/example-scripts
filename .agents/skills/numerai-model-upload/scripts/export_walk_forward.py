"""Export a completed Numerai walk-forward checkpoint as a self-contained pickle.

Use the trainer's Python with its locked LightGBM, pandas and cloudpickle.
This step is offline. Validate the pickle separately on the live inputs.
"""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import FunctionType


def export(checkpoint, output):
    import cloudpickle
    import lightgbm as lgb

    state = json.loads(checkpoint.read_bytes())
    settings = state["settings"]
    n = state["completed"]
    if n != len(settings["starts"]) or state["model"] != f"model-{n}.txt":
        raise ValueError("Finish training before exporting the final checkpoint.")
    if settings["preprocessing"] != "ordered numeric columns, native missing values":
        raise ValueError("Unsupported preprocessing. Use the matching exporter.")
    if settings["lightgbm"] != lgb.__version__:
        raise ValueError("Use the LightGBM version that trained this checkpoint.")

    raw = (checkpoint.parent / state["model"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != state["sha256"]:
        raise ValueError("Use the matching model and checkpoint.")
    model = lgb.Booster(model_str=raw.decode())
    features = settings["features"]
    if model.feature_name() != features or model.num_trees() != state["trees"]:
        raise ValueError(
            "Checkpoint feature order or tree count differs from the model."
        )

    def predict(live_features, live_benchmark_models):
        import pandas as pd

        scores = model.predict(live_features[features])
        return (
            pd.Series(scores, index=live_features.index)
            .rank(pct=True)
            .to_frame("prediction")
        )

    # Cloudpickle saves both the code filename and the module's __file__.
    # Keep the trained model and feature order in the closure, without local paths.
    portable = FunctionType(
        predict.__code__.replace(co_filename=Path(__file__).name),
        {},
        closure=predict.__closure__,
    )
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "model.pkl"
        with path.open("wb") as stream:
            cloudpickle.dump(portable, stream)
        path.replace(output)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Example from the skill directory
  python -IB scripts/export_walk_forward.py "$workspace/walk-forward/model/checkpoint.json" "$workspace/model.pkl" --json

Exit codes
  0  Export saved
  1  Incompatible checkpoint, missing dependency or export failure
  2  Invalid arguments
""",
    )
    parser.add_argument(
        "checkpoint", type=Path, help="Final checkpoint.json beside its model"
    )
    parser.add_argument(
        "output", type=Path, help="Destination .pkl in an existing directory"
    )
    parser.add_argument(
        "--json", action="store_true", help="Return the saved path as JSON"
    )
    args = parser.parse_args()
    if (
        args.output.suffix != ".pkl"
        or args.output.resolve() == args.checkpoint.resolve()
    ):
        parser.error("Choose a separate .pkl destination.")
    try:
        export(args.checkpoint, args.output)
    except (KeyError, TypeError, json.JSONDecodeError):
        sys.exit(
            "Invalid checkpoint. Use the final checkpoint.json from the bundled trainer."
        )
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"Export failed: {exc}")
    path = str(args.output.resolve())
    print(json.dumps({"ok": True, "model": path}) if args.json else f"Saved {path}")


if __name__ == "__main__":
    main()

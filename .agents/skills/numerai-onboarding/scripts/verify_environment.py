"""Write install constraints or verify the installed pins and reload a tiny model.

Use the hosted Python (3.11+ for tomllib). Writing constraints needs only the
standard library. Verification needs the six model packages and their dependencies
at the tagged lock's versions. Neither mode installs packages.
"""

import argparse
import json
import re
import sys
import tempfile
from contextlib import redirect_stdout
from importlib import metadata
from pathlib import Path

REQUIRED = ("pandas", "numpy", "pyarrow", "lightgbm", "scikit-learn", "cloudpickle")


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_versions(packages):
    locked = {}
    for package in packages:
        locked.setdefault(canonical(package["name"]), set()).add(package["version"])

    return locked


def write_constraints(packages, path):
    """Constrain direct and transitive dependencies without installing the entire image."""
    locked = locked_versions(packages)
    if not set(REQUIRED) <= locked.keys():
        raise ValueError("Missing required packages. Check the hosted image and lock.")
    lines = []
    for name, versions in sorted(locked.items()):
        if len(versions) != 1:
            raise ValueError(
                f"{name} has multiple pins. Resolve the lock markers first."
            )
        version = next(iter(versions))
        # A constraints file is installer input. Only emit literal name==version pins.
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9!._+-]*", version
        ):
            raise ValueError("Expected literal package names and versions in the lock.")
        lines.append(f"{name}=={version}\n")
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "constraints.txt"
        temp.write_text("".join(lines), encoding="utf-8")
        temp.replace(path)
    return len(lines)


def verify(packages, installed, required):
    locked = locked_versions(packages)
    errors = []
    for name in sorted(
        {canonical(n) for n in required} | (installed.keys() & locked.keys())
    ):
        versions = locked.get(name, set())
        if not versions:
            errors.append(f"{name} is absent from the lock. Check the image tag.")
        elif len(versions) > 1:
            errors.append(
                f"{name} has multiple pins. Resolve the lock markers before proceeding."
            )
        elif installed.get(name) not in versions:
            errors.append(
                f"{name}=={next(iter(versions))} required, found {installed.get(name, 'missing')}"
            )
    if errors:
        raise ValueError("\n".join(errors))
    return len(installed.keys() & locked.keys())


def smoke_test():
    import cloudpickle
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    from sklearn.utils.validation import check_array

    frame = pd.DataFrame({"feature": np.arange(32, dtype="float32")})
    x = pa.Table.from_pandas(frame).to_pandas()
    model = lgb.LGBMRegressor(
        n_estimators=3, min_child_samples=2, n_jobs=1, random_state=42, verbosity=-1
    )
    model.fit(x, x.feature)
    restored = cloudpickle.loads(cloudpickle.dumps(model))
    check_array(x)
    y = restored.predict(x)
    if (
        y.shape != (len(x),)
        or not np.isfinite(y).all()
        or not np.array_equal(y, model.predict(x))
    ):
        raise ValueError("Tiny model predictions changed after reload or were invalid.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples from the skill directory (use the actual hosted version)
  python -IB scripts/verify_environment.py --python 3.13 --lock /path/to/poetry.lock --write-constraints /path/to/constraints.txt --json
  python -IB scripts/verify_environment.py --python 3.13 --lock /path/to/poetry.lock --json

Exit codes
  0  Constraints written or verification passed
  1  Constraint generation, dependency or reload check failed
  2  Invalid arguments or incompatible Python
  3  Missing, unreadable or invalid lock
""",
    )
    parser.add_argument(
        "--python", required=True, help="Hosted Python version, e.g. 3.13"
    )
    parser.add_argument(
        "--lock", type=Path, required=True, help="Local copy of the tagged poetry.lock"
    )
    parser.add_argument(
        "--write-constraints",
        type=Path,
        metavar="PATH",
        help="Write exact pins for pip or uv before installing. Skip environment verification.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Write one JSON object on success. Errors go to stderr.",
    )
    args = parser.parse_args()
    actual = f"{sys.version_info.major}.{sys.version_info.minor}"
    expected = re.fullmatch(r"(\d+\.\d+)(?:\.\d+)?", args.python)
    if not expected or expected[1] != actual:
        parser.error(
            f"Hosted Python {args.python}, running {actual}. Choose the matching interpreter."
        )
    try:
        import tomllib
    except ImportError:
        parser.error("Reading the hosted lock requires Python 3.11 or newer.")

    try:
        with args.lock.open("rb") as f:
            packages = tomllib.load(f).get("package")
        if (
            not isinstance(packages, list)
            or not packages
            or not all(
                isinstance(p, dict)
                and isinstance(p.get("name"), str)
                and isinstance(p.get("version"), str)
                for p in packages
            )
        ):
            raise ValueError("Expected [[package]] entries with names and versions.")
    except (OSError, ValueError) as exc:
        print(
            f"Cannot read {args.lock}. Check the tagged poetry.lock. {exc}",
            file=sys.stderr,
        )
        sys.exit(3)
    if args.write_constraints is not None:
        if args.write_constraints.resolve() == args.lock.resolve():
            parser.error("Choose a constraints path separate from the lock.")
        count = write_constraints(packages, args.write_constraints)
        if args.json:
            print(
                json.dumps({"constraints": str(args.write_constraints), "pins": count})
            )
        else:
            print(f"Wrote {count} constraints. Run verification after installing.")
        return

    installed = {
        canonical(d.metadata["Name"]): d.version for d in metadata.distributions()
    }
    count = verify(packages, installed, REQUIRED)
    with redirect_stdout(sys.stderr):
        smoke_test()
    if args.json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "python": actual,
                    "matched_pins": count,
                    "model_reloaded": True,
                }
            )
        )
    else:
        print(
            f"Python {actual}, {count} installed pins matched, tiny model reload passed."
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            f"Environment check failed ({type(exc).__name__}): {exc}"
        ) from exc

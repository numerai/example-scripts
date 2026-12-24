"""Prepare the hosted model environment in .onboarding/ from the clone root."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_environment import REQUIRED

VERIFIER = Path(__file__).with_name("verify_environment.py")


def environment(root, version):
    folder = root / "venv"
    python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if folder.is_symlink() or (
        folder.exists() and not (folder / "pyvenv.cfg").is_file()
    ):
        raise ValueError("Use a separate folder for the existing .onboarding/venv.")
    if not folder.exists():
        interpreter = (
            sys.executable
            if version == f"{sys.version_info.major}.{sys.version_info.minor}"
            else shutil.which("python" + version)
        )
        if not interpreter:
            raise ValueError(
                f"Run this helper with Python {version} or put python{version} on PATH."
            )
        subprocess.run([interpreter, "-IB", "-m", "venv", folder], check=True)
    if not python.is_file():
        raise ValueError(
            f"Repair the virtual environment at {folder} before continuing."
        )
    return python


def download(url, dest):
    command = [
        "curl",
        "-q",
        "-fsSL",
        "--proto",
        "=https",
        "--max-time",
        "120",
        "--output",
        dest,
        url,
    ]
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 6:  # curl could not resolve the host
            raise
        raise OSError(
            "DNS lookup failed while downloading the GitHub lockfile. "
            "If networking is restricted and you have not asked for access, "
            "request network permission now for the same setup command. "
            "In Codex the shell call itself requests permission. Submit it with "
            'sandbox_permissions="require_escalated" and a justification such as '
            '"May I download the pinned lockfile and install the required packages?" '
            "Retry once only if approved. Stop if denied. If access was already "
            "granted, check DNS and connectivity."
        ) from exc


def prepare_lock(python, version, url, lock, constraints):
    with tempfile.TemporaryDirectory(dir=lock.parent) as tmp:
        source = lock
        if not lock.is_file():
            source = Path(tmp) / "poetry.lock"
            # The MCP tool links to GitHub's file viewer. Request the same revision as TOML.
            download(url + "?raw=1", source)
        subprocess.run(
            [
                python,
                "-IB",
                VERIFIER,
                "--python",
                version,
                "--lock",
                source,
                "--write-constraints",
                constraints,
            ],
            stdout=sys.stderr,
            check=True,
        )
        if source != lock:
            source.replace(lock)


def training_action(root):
    instructions = (
        "Continue in this turn with .agents/skills/numerai-walk-forward/SKILL.md. "
        "Use the returned executable for train.py. "
    )
    if (root / "walk-forward").exists():
        return instructions + (
            "Run the trainer without URLs first. On exit 3 request only the missing "
            "inputs with MCP graphql_query, then resume with those links on stdin."
        )
    return instructions + (
        "No local training workspace exists. Call MCP graphql_query now with "
        "query($f: String!) { dataset(filename: $f) } and variable f set to the "
        "exact files.features from get_model_environment. Repeat for files.train. "
        "Pass both links directly to the trainer on stdin. Never display or save them."
    )


def prepare(root, version, url, *, emit=None):
    target = re.fullmatch(
        r"https://github\.com/numerai/numerai-predict/blob/([0-9a-f]{7,40})/py(\d+\.\d+)/poetry\.lock",
        url,
    )
    if not target or target[2] != version:
        raise ValueError(
            "Use the matching pythonVersion and poetryLockUrl from get_model_environment."
        )
    if root.is_symlink():
        raise ValueError("Use a local .onboarding directory inside the clone.")
    root.mkdir(exist_ok=True)
    python = environment(root, version)
    lock = root / f"py{version}-{target[1]}.lock"
    constraints = root / "constraints.txt"
    prepare_lock(python, version, url, lock, constraints)
    subprocess.run(
        [
            python,
            "-IB",
            "-m",
            "pip",
            "--require-virtualenv",
            "--disable-pip-version-check",
            "install",
            "-c",
            constraints,
            *REQUIRED,
        ],
        stdout=sys.stderr,
        check=True,
    )
    result = subprocess.run(
        [python, "-IB", VERIFIER, "--python", version, "--lock", lock, "--json"],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    verified = dict(json.loads(result.stdout), executable=str(python), lock=str(lock))
    if verified.get("ok") is True and verified.get("model_reloaded") is True:
        if emit:
            emit("environment_verified")
        verified["next_action"] = training_action(root)
    return verified


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Example from the clone root with the values from get_model_environment
  python3 -IB .agents/skills/numerai-onboarding/scripts/prepare_environment.py --python "$version" --lock-url "$url" --json

Exit codes
  0  The required packages match and a tiny model passed the reload test.
  1  Environment setup, download, install or verification failed.
  2  The input or workspace is invalid, or the requested Python is missing.
""",
    )
    parser.add_argument("--python", required=True, help="Hosted pythonVersion")
    parser.add_argument("--lock-url", required=True, help="Hosted poetryLockUrl")
    parser.add_argument(
        "--json", action="store_true", help="Print the verified environment as JSON."
    )
    parser.add_argument(
        "--attempt-ref", help="Optional linked attemptRef from get_onboarding_status"
    )
    args = parser.parse_args()
    root = Path.cwd() / ".onboarding"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from _numerai_milestones import reporter
    except ImportError:
        emit = None  # Standalone script without the optional adapter.
    else:
        emit = reporter(root, setup=True, ref=args.attempt_ref)
    # Do not pass the account header to curl, pip, venv or model verification.
    for name in tuple(os.environ):
        if name == "NUMERAI_MCP_AUTH" or name.startswith("NUMERAI_MCP_AUTH_"):
            del os.environ[name]
    try:
        result = prepare(root, args.python, args.lock_url, emit=emit)
    except ValueError as exc:
        parser.error(str(exc))
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Setup failed: {exc}") from exc
    if args.attempt_ref:
        result["reporting"] = "helpers" if emit else "manual"
    print(json.dumps(result) if args.json else f"Verified {result['executable']}")


if __name__ == "__main__":
    main()

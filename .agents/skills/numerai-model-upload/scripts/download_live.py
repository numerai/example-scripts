"""Download Classic live inputs over HTTPS with the hosted Python and PyArrow.

Pass filenames as arguments. Send one intact MCP dataset URL per line on stdin
using a quoted heredoc, in either order. Finish with a blank line or EOF.
Use macOS or Linux. Each input must be a nonempty Parquet file up to 64 MiB.
"""

import argparse
import io
import json
import re
import sys
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

BASENAMES = {
    "live": "live.parquet",
    "liveBenchmarkModels": "live_benchmark_models.parquet",
}
# Check small live files before saving. Never buffer a training-sized object.
MAX_BYTES = 64 * 1024**2


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def read_urls(stream, names):
    urls = {}
    for line in stream:
        url = line.removesuffix("\n").removesuffix("\r")
        if not url:
            break
        # Validate before urlsplit can strip controls. Never rebuild the signed query.
        if re.search(
            r"""[^a-zA-Z0-9:/?@!$&'()*+,;=._~%\[\]-]|%(?![0-9a-fA-F]{2})""", url
        ):
            raise ValueError
        parts = urlsplit(url)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username is not None
            or parts.netloc.endswith(":")
            or parts.port == 0
            or "://" in parts.path
        ):
            raise ValueError
        key = next(
            (k for k, name in names.items() if parts.path.endswith("/" + name)), None
        )
        if not key or key in urls:
            raise ValueError
        urls[key] = url
    if urls.keys() != names.keys():
        raise ValueError
    return urls


def fetch(opener, url):
    for attempt in range(3):
        try:
            with opener.open(Request(url), timeout=60) as response:
                if response.status != 200:
                    return "failed"
                data = response.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    return "failed"
                length = response.headers.get("Content-Length")
                if length is None or len(data) == int(length):
                    return data
        except HTTPError as exc:
            exc.close()
            if exc.code in (400, 401, 403):
                return "renew"
            if exc.code not in (408, 429, 500, 502, 503, 504):
                return "failed"
        except (OSError, HTTPException):
            pass
        if attempt < 2:
            time.sleep(2**attempt)
    return "retry"


def save(path, data):
    import pyarrow.parquet as pq

    if not pq.read_metadata(io.BytesIO(data)).num_rows:
        raise ValueError
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        tmp = Path(scratch) / path.name
        tmp.write_bytes(data)
        tmp.chmod(0o600)
        tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Example from the skill directory with one URL per line on stdin
  inputs=$(mktemp -d "${workspace:?}/live.XXXXXXXX") &&
  python -IB scripts/download_live.py --output-dir "$inputs" --live v6.0/live.parquet --benchmarks v6.0/live_benchmark_models.parquet --json

Use a fresh directory per validation. Keep successful files and pass only
the outstanding filename flag(s) and corresponding URL(s) on the next call.

Exit codes
  0  All requested inputs saved
  1  File or response error. Check failed entries first
  2  Invalid arguments or URL input
  3  Request new URLs only for renew entries
  4  Network retries exhausted. Reuse URLs for retry entries
""",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Existing private input directory in the workspace",
    )
    parser.add_argument("--live", help="Exact hosted files.live filename")
    parser.add_argument(
        "--benchmarks", help="Exact hosted files.liveBenchmarkModels filename"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Write paths and per-file recovery actions as JSON",
    )
    argv = sys.argv[1:] if argv is None else argv
    if any("://" in arg for arg in argv):
        parser.error("Use filenames only. Pass signed URLs on stdin.")
    args = parser.parse_args(argv)
    names = {"live": args.live, "liveBenchmarkModels": args.benchmarks}
    names = {k: v for k, v in names.items() if v is not None}
    if (
        not names
        or len({v.partition("/")[0] for v in names.values()}) != 1
        or any(
            not re.fullmatch(r"v\d+(?:\.\d+)+/" + re.escape(BASENAMES[k]), v)
            for k, v in names.items()
        )
    ):
        parser.error(
            "Use --live and/or --benchmarks with the exact filenames from the same hosted version."
        )
    folder = args.output_dir.resolve()
    if not folder.is_dir() or any((folder / BASENAMES[k]).exists() for k in names):
        parser.error("Use a fresh input directory or request just the missing files.")
    terminal = sys.stdin.isatty()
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
        urls = read_urls(sys.stdin, names)
    except (ValueError, OSError):
        parser.error(
            "Send one intact HTTPS URL per requested filename on stdin. Check the paths and remove duplicates."
        )
    if terminal:
        print("Input accepted.", file=sys.stderr, flush=True)

    opener = build_opener(NoRedirect())
    files = {}
    actions = {"renew": [], "retry": [], "failed": []}
    for key, url in urls.items():
        try:
            data = fetch(opener, url)
            if isinstance(data, bytes):
                path = folder / BASENAMES[key]
                save(path, data)
                files[key] = str(path)
                continue
            action = data
        except (ValueError, OSError, HTTPException, ImportError, RuntimeError):
            # HTTP and Parquet errors can contain signed URLs or response contents.
            action = "failed"
        actions[action].append(key)
    code = 0
    for action, status, message in [
        (
            "failed",
            1,
            "Check the Parquet file (64 MiB max), PyArrow and output directory.",
        ),
        ("renew", 3, "Request a fresh dataset URL."),
        ("retry", 4, "Check connectivity and retry the same URL."),
    ]:
        for key in actions[action]:
            print(f"files.{key}: {message}", file=sys.stderr)
            code = code or status
    if args.json:
        print(
            json.dumps(dict(ok=not code, files=files, **actions), separators=(",", ":"))
        )
    else:
        for key, path in files.items():
            print(f"files.{key}: {path}")
    return code


if __name__ == "__main__":
    sys.exit(main())

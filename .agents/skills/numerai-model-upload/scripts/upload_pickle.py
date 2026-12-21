"""Send one validated pickle by HTTPS PUT. Never creates or registers a model.

Use Python 3.11+. Supply the signed URL on stdin with a quoted heredoc or pipe.
Keep it out of arguments, messages, files and logs.
"""

import argparse
import hashlib
import json
import re
import sys
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import unquote, urlsplit


def destination(stream):
    url = stream.readline().rstrip("\r\n")
    # Reject controls before parsing and preserve the literal signed path and query.
    if (
        stream.readline() not in ("", "\n", "\r\n")
        or re.search(r"[^\x21-\x7e]|[#\\]|%(?![0-9a-fA-F]{2})", url)
        or not url.startswith("https://")
    ):
        raise ValueError
    parts = urlsplit(url)
    if (
        not parts.hostname
        or parts.username is not None
        or parts.port == 0
        or parts.netloc.endswith(":")
        or not parts.path
    ):
        raise ValueError
    return parts.hostname, parts.port, url[len("https://") + len(parts.netloc) :]


def upload(target, payload):
    host, port, path = target
    # One connection, no redirects or automatic retries. A lost reply can follow a successful PUT.
    conn = HTTPSConnection(host, port, timeout=120)
    started = False
    try:
        conn.connect()
        started = True
        conn.request(
            "PUT",
            path,
            body=payload,
            headers={"Content-Type": "application/octet-stream"},
        )
        with conn.getresponse() as response:
            code = response.status
            if 200 <= code < 300:
                return "uploaded"
            if code in (400, 401, 403):
                body = response.read(4096).lower()
                if any(
                    s in body
                    for s in (
                        b"request has expired",
                        b"expiredtoken",
                        b"requestexpired",
                    )
                ):
                    return "expired"
            return "uncertain" if code == 408 or code >= 500 else "failed"
    except (OSError, HTTPException, ValueError):
        return "uncertain" if started else "failed"
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Example from the skill directory. Replace the middle line with the exact URL.
python -IB scripts/upload_pickle.py "$workspace/model.pkl" --sha256 "$digest" --json <<'NUMERAI_UPLOAD'
SIGNED_UPLOAD_URL
NUMERAI_UPLOAD

Exit codes
  0  Uploaded, register the returned filename through MCP
  1  Local check or HTTPS transfer failed
  2  Invalid arguments or stdin
  3  Authorization expired, request a new one
  4  Outcome uncertain, check status before retrying
""",
    )
    parser.add_argument(
        "model", type=Path, help="The exact file tested by validate_export.py"
    )
    parser.add_argument(
        "--sha256", required=True, help="sha256 from the validation JSON"
    )
    parser.add_argument(
        "--json", action="store_true", help="Return a compact transfer result"
    )
    if any("://" in arg for arg in sys.argv[1:]):
        parser.error("Use stdin for the upload URL, such as a quoted heredoc.")
    args = parser.parse_args()
    terminal = sys.stdin.isatty()
    if terminal:
        import termios

        if termios.tcgetattr(sys.stdin)[3] & termios.ECHO:
            parser.error(
                "Use a quoted heredoc or a pipe instead of an echoing terminal."
            )
        print(
            "Private input ready. End the last URL with two newlines.",
            file=sys.stderr,
            flush=True,
        )
    try:
        target = destination(sys.stdin)
        # Decode only the object key for registration. PUT needs the exact signed path.
        path = target[2].partition("?")[0]
        filename = unquote(path, errors="strict").rsplit("/", 1)[-1]
        if not filename or not filename.isprintable() or "\\" in filename:
            raise ValueError
    except (ValueError, OSError):
        parser.error("Send exactly one intact HTTPS upload URL on stdin.")
    if terminal:
        print("Input accepted.", file=sys.stderr, flush=True)
    try:
        payload = args.model.read_bytes()
    except OSError:
        sys.exit("Cannot read the tested pickle.")
    if not payload or hashlib.sha256(payload).hexdigest() != args.sha256:
        sys.exit(
            "File differs from the validated pickle. Validate again before uploading."
        )

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from _numerai_milestones import reporter
    except ImportError:
        emit = None  # Standalone script without the optional adapter.
    else:
        emit = reporter(args.model)
    if emit:
        emit.reconcile(args.sha256)
    status = upload(target, payload)
    code, message = {
        "uploaded": (0, f"Transfer succeeded. Register {filename} through MCP."),
        "failed": (1, "Transfer failed. Check HTTPS trust and authorization."),
        "expired": (3, "Authorization expired. Request a fresh upload URL."),
        "uncertain": (4, "Transfer outcome unknown. Check status before retrying."),
    }[status]
    if args.json:
        result = {"ok": code == 0, "status": status}
        if code == 0:
            result["filename"] = filename
        print(json.dumps(result))
    if code or not args.json:
        print(message, file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    sys.exit(main())

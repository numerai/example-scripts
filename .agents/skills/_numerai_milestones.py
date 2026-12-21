"""Optional reporting for the local helpers. Uses only the standard library."""

from contextlib import closing
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import ssl
import sys
import tempfile

# Domain events belong to reusable helpers. Only this adapter knows course keys.
STEPS = {
    "environment_verified": "env.ready",
    "fit_ready": "data.ready",
    "training_verified": "model.trained",
    "export_test_passed": "model.exported",
}
ROOT = Path(__file__).resolve().parents[2] / ".onboarding"
EVIDENCE = "local-verification.json"
AUTH = "NUMERAI_MCP_AUTH"
MODE = "NUMERAI_AUTO_MILESTONES"
# Pin the exact HTTPS origin written by the staging installer without publishing
# its hostname. The digest is an allowlist entry, not a secret.
STAGING_ORIGIN_SHA256 = (
    "8c2f8daf17a9c68109e1bcdad47127c36e3e907f283db5d22c1c905f60c0f53e"
)
LOCAL_PORT = "NUMERAI_LOCAL_MCP_PORT"
UNAVAILABLE = "Progress unavailable. Recheck status before upload."
PROTOCOL = "2026-07-28"
UPDATE = "update_onboarding_status"
STATUS = "get_onboarding_status"


class Unavailable(Exception):
    """Do not surface response bodies, headers or underlying transport errors."""


class Interrupted(Unavailable):
    """The server may already have saved the change."""


def connection():
    """Read a header supplied by the parent process. Never open client settings."""
    mode = os.environ.get(MODE)
    port = os.environ.get(LOCAL_PORT)
    if mode == "staging":
        origin = os.environ.get("NUMERAI_MCP_ORIGIN_STAGING", "")
        if (
            port is not None
            or hashlib.sha256(origin.encode()).hexdigest() != STAGING_ORIGIN_SHA256
        ):
            return None
        host = origin.removeprefix("https://")
        header = os.environ.get("NUMERAI_MCP_AUTH_STAGING")
    elif mode == "1":
        # With multiple profiles there is no way to infer the agent's target.
        # Let its MCP connection report progress instead.
        if any(k.startswith((AUTH + "_", "NUMERAI_MCP_ORIGIN_")) for k in os.environ):
            return None
        host = "api-tournament.numer.ai"
        origin = os.environ.get("NUMERAI_MCP_ORIGIN", "https://" + host)
        if origin != "https://" + host:
            return None
        header = os.environ.get(AUTH)
    else:
        return None
    if not header:
        return None
    if not re.fullmatch(r"Token [A-Za-z0-9_-]+\$[A-Za-z0-9_-]+", header):
        raise Unavailable
    try:
        # The local simulator accepts only its own synthetic credentials.
        if port is not None:
            if (
                not header.startswith("Token local$")
                or not re.fullmatch("[0-9]{1,5}", port)
                or not 0 < int(port) <= 65535
            ):
                raise Unavailable
            cert = Path(os.environ["SSL_CERT_FILE"]).with_name("local.pem")
            context = ssl.create_default_context(cafile=str(cert))
            return Client("127.0.0.1", int(port), header, context)
        if header.startswith("Token local$"):
            raise Unavailable
        return Client(host, 443, header, ssl.create_default_context())
    except (OSError, ValueError, KeyError):
        raise Unavailable from None


class Client:
    def __init__(self, host, port, header, context):
        self.host, self.port = host, port
        self.header, self.context = header, context

    def call(self, tool, arguments):
        params = {
            "name": tool,
            "arguments": arguments,
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": PROTOCOL,
                "io.modelcontextprotocol/clientCapabilities": {},
                "io.modelcontextprotocol/clientInfo": {
                    "name": "numerai-helpers",
                    "version": "1",
                },
            },
        }
        body = json.dumps(dict(jsonrpc="2.0", id=1, method="tools/call", params=params))
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL,
            "Mcp-Method": "tools/call",
            "Mcp-Name": tool,
            "Authorization": self.header,
        }
        # A stateless call to Numerai. Do not redirect or forward the key.
        try:
            with closing(
                http.client.HTTPSConnection(
                    self.host, self.port, context=self.context, timeout=2
                )
            ) as conn:
                conn.request("POST", "/mcp", body, headers)
                response = conn.getresponse()
                if response.status >= 500:
                    raise Interrupted
                if response.status != 200:
                    raise Unavailable
                reply = json.loads(response.read(65536))
            result = reply["result"]
            if reply["id"] != 1 or "error" in reply or result.get("isError"):
                raise Unavailable
            status = json.loads(result["content"][0]["text"])
            if not isinstance(status, dict) or not isinstance(
                status.get("stepsDone"), list
            ):
                raise Unavailable
            return status
        except (OSError, http.client.HTTPException):
            raise Interrupted from None
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            raise Unavailable from None


def same_run(status, ref):
    if status.get("attemptRef") != ref:
        raise Unavailable
    return status


def evidence():
    path = ROOT / EVIDENCE
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024:
        return {}
    data = json.loads(path.read_bytes())
    return data if isinstance(data, dict) else {}


def save(data):
    # Store only local test results, never credentials, delivery state or server
    # progress. A torn write must not replace the previous verification.
    with tempfile.NamedTemporaryFile(dir=ROOT, mode="w", delete=False) as output:
        temp = Path(output.name)
        try:
            json.dump(data, output)
            output.close()
            temp.replace(ROOT / EVIDENCE)
        finally:
            temp.unlink(missing_ok=True)


class Reporter:
    def __init__(self, client, ref):
        self.client, self.ref = client, ref

    def report(self, step):
        if self.client is None:
            raise Unavailable
        args = {"attemptRef": self.ref, "reportStep": step}
        try:
            status = self.client.call(UPDATE, args)
        except Interrupted:
            # The same step and attempt are safe to retry once.
            status = self.client.call(UPDATE, args)
        if step not in same_run(status, self.ref)["stepsDone"]:
            raise Unavailable
        return status

    def __call__(self, event, value=True):
        try:
            facts = evidence()
            if facts.get("attemptRef") != self.ref:
                raise Unavailable
            facts[event] = value
            save(facts)
            self.report(STEPS[event])
        except (OSError, ValueError, Unavailable):
            print(UNAVAILABLE, file=sys.stderr)
            return False
        return True

    def reconcile(self, digest):
        """The transfer has network access even if the export test ran offline."""
        try:
            facts = evidence()
            if (
                self.client is None
                or facts.get("attemptRef") != self.ref
                or facts.get("export_test_passed") != digest
            ):
                raise Unavailable
            status = same_run(self.client.call(STATUS, {}), self.ref)
            if status.get("nextStep") not in ("prepare_upload", "retry_upload"):
                raise Unavailable
            for event, step in STEPS.items():
                if step not in status["stepsDone"]:
                    if event != "export_test_passed" and facts.get(event) is not True:
                        raise Unavailable
                    status = self.report(step)
        except (OSError, ValueError, Unavailable):
            print(UNAVAILABLE, file=sys.stderr)
            return False
        return True


def reporter(path, *, setup=False, ref=None):
    """Bind once before work. A key alone never activates a standalone helper."""
    try:
        if ROOT.is_symlink() or Path(path).resolve() not in (ROOT, ROOT / "model.pkl"):
            return None
        if not setup:
            ref = evidence().get("attemptRef")
        client = None
        if isinstance(ref, str) and re.fullmatch("[a-f0-9]{64}", ref):
            client = connection()
            # A later tool call can lose access to the header. Its successful
            # local tests still matter when the uploader has access again.
            if not setup and os.environ.get(MODE) in ("1", "staging"):
                return Reporter(client, ref)
        if setup and client:
            ROOT.mkdir(exist_ok=True)
            save({"attemptRef": ref})
        elif setup and "attemptRef" in evidence():
            (ROOT / EVIDENCE).unlink(missing_ok=True)
        if client:
            return Reporter(client, ref)
    except (OSError, ValueError, RuntimeError, Unavailable):
        print(UNAVAILABLE, file=sys.stderr)
    return None

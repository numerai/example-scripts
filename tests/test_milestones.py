"""Exercise the helper contract without a user profile, credentials or live services."""

from contextlib import redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

SKILLS = Path(__file__).resolve().parents[1] / ".agents/skills"
sys.path.insert(0, str(SKILLS))
sys.path.insert(0, str(SKILLS / "numerai-onboarding/scripts"))
import _numerai_milestones as local  # noqa: E402
import follow_upload as hosted  # noqa: E402

REF = "a" * 64
DIGEST = "b" * 64
STEPS = list(local.STEPS.values())


def status(step="prepare_upload", done=(), ref=REF, upload="pickle"):
    complete = step == "complete"
    return dict(
        attemptRef=ref,
        attempt="complete" if complete else "open",
        nextStep=step,
        complete=complete,
        stepsDone=list(done),
        model=dict(id="model"),
        hosted=dict(
            pickleId=upload,
            liveScheduled=True,
            diagnostics=(
                "done" if step in ("confirm_schedule", "complete") else "running"
            ),
        ),
    )


def response(value, code=200):
    result = Mock(status=code)
    result.read.return_value = json.dumps(value).encode()
    return result


def success(**kwargs):
    return response(
        {"id": 1, "result": {"content": [{"text": json.dumps(status(**kwargs))}]}}
    )


class ReporterTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.home = Path(tmp).resolve()
        self.work = self.home / "clone/.onboarding"
        self.work.mkdir(parents=True)
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "NUMERAI_AUTO_MILESTONES": "1",
                    local.AUTH: "Token fixture$test-only",
                },
                clear=True,
            )
        )
        self.enterContext(patch.object(local, "ROOT", self.work))
        self.enterContext(patch.object(local.ssl, "create_default_context"))
        self.connect = self.enterContext(
            patch.object(local.http.client, "HTTPSConnection")
        )
        self.conn = self.connect.return_value
        self.err = self.enterContext(redirect_stderr(io.StringIO()))

    def bind(self):
        return local.reporter(self.work, setup=True, ref=REF)

    def tearDown(self):
        self.assertNotIn("test-only", self.err.getvalue())
        self.assertNotIn("test-only", str(local.evidence()))

    def test_legacy_setup_off_and_standalone_do_not_use_a_key(self):
        self.assertIsNone(local.reporter(self.work, setup=True))
        self.assertIsNone(local.reporter(self.work))
        self.assertIsNone(local.reporter(self.home, setup=True, ref=REF))
        os.environ["NUMERAI_AUTO_MILESTONES"] = "0"
        self.assertIsNone(self.bind())
        del os.environ["NUMERAI_AUTO_MILESTONES"]
        del os.environ[local.AUTH]
        self.assertIsNone(self.bind())
        self.assertFalse(local.evidence())
        self.connect.assert_not_called()

    def test_rollback_does_not_resume_automatically(self):
        self.assertIsNotNone(self.bind())
        self.assertIsNone(local.reporter(self.work, setup=True))
        self.assertIsNone(local.reporter(self.work))
        self.connect.assert_not_called()

    def test_runtime_header_never_goes_to_files_or_a_configured_host(self):
        env = os.environ
        env["NUMERAI_MCP_URL"] = "https://example.org"
        self.conn.getresponse.return_value = success(done=STEPS[:1])
        self.assertTrue(self.bind()("environment_verified"))
        self.assertEqual(self.connect.call_args.args, ("api-tournament.numer.ai", 443))
        self.assertEqual(
            list(self.home.rglob("*.*")), [self.work, self.work / local.EVIDENCE]
        )
        self.assertNotIn("test-only", (self.work / local.EVIDENCE).read_text())
        self.assertNotIn("test-only", str(self.conn.request.call_args.args[:3]))
        self.assertNotIn("test-only", repr(self.bind().client))

    def test_missing_or_invalid_header_never_connects(self):
        for header in (
            "",
            "Bearer bad",
            "Token fixture$test-only\r\nextra: data",
            "Token local$test-only",
        ):
            os.environ[local.AUTH] = header
            self.assertIsNone(self.bind())
        self.connect.assert_not_called()

    def test_preview_header_never_goes_to_production(self):
        os.environ["NUMERAI_MCP_ORIGIN"] = "https://api.staging.example"
        self.assertIsNone(self.bind())
        self.connect.assert_not_called()

    def test_ambiguous_target_does_not_select_production(self):
        for name in (
            "NUMERAI_MCP_AUTH_STAGING",
            "NUMERAI_MCP_ORIGIN_STAGING",
            "NUMERAI_MCP_AUTH_LOCAL",
            "NUMERAI_MCP_AUTH_PREVIEW",
        ):
            with self.subTest(name=name), patch.dict(os.environ, {name: "set"}):
                self.assertIsNone(self.bind())
        self.connect.assert_not_called()

    def test_staging_requires_its_own_header_and_pinned_origin(self):
        origin = "https://api.staging.example"
        pin = hashlib.sha256(origin.encode()).hexdigest()
        header = "Token staging$test-only"
        with patch.object(local, "STAGING_ORIGIN_SHA256", pin):
            os.environ["NUMERAI_AUTO_MILESTONES"] = "staging"
            os.environ["NUMERAI_MCP_ORIGIN_STAGING"] = origin
            self.assertIsNone(self.bind())
            os.environ["NUMERAI_MCP_AUTH_STAGING"] = header
            for wrong in ("", origin + ".invalid", "https://api-tournament.numer.ai"):
                os.environ["NUMERAI_MCP_ORIGIN_STAGING"] = wrong
                self.assertIsNone(self.bind())
            os.environ["NUMERAI_MCP_ORIGIN_STAGING"] = origin
            with patch.dict(os.environ, {local.LOCAL_PORT: "4567"}):
                self.assertIsNone(self.bind())
            self.connect.assert_not_called()
            self.conn.getresponse.return_value = success(done=STEPS[:2])
            self.assertTrue(self.bind()("environment_verified"))
            del os.environ[local.AUTH]
            self.assertTrue(local.reporter(self.work)("fit_ready"))
            self.assertEqual(self.connect.call_count, 2)
            for call in self.connect.call_args_list:
                self.assertEqual(call.args, ("api.staging.example", 443))
            for call in self.conn.request.call_args_list:
                self.assertEqual(call.args[3]["Authorization"], header)

    def test_preserves_export_test_when_one_shell_filters_the_header(self):
        self.bind()
        header = os.environ.pop(local.AUTH)
        emit = local.reporter(self.work)
        self.assertFalse(emit("export_test_passed", DIGEST))
        self.assertFalse(emit.reconcile(DIGEST))
        self.connect.assert_not_called()
        os.environ[local.AUTH] = header
        self.conn.getresponse.side_effect = [
            success(done=STEPS[:3]),
            success(done=STEPS),
        ]
        self.assertTrue(local.reporter(self.work / "model.pkl").reconcile(DIGEST))
        self.assertEqual(self.conn.request.call_count, 2)
        os.environ["NUMERAI_AUTO_MILESTONES"] = "0"
        self.assertIsNone(local.reporter(self.work))

    def test_simulator_is_loopback_only_with_synthetic_credentials(self):
        os.environ[local.LOCAL_PORT] = "4567"
        os.environ["SSL_CERT_FILE"] = str(self.home / "trust.pem")
        self.assertIsNone(self.bind())
        os.environ[local.AUTH] = "Token local$test-only"
        self.conn.getresponse.return_value = success(done=STEPS[:1])
        self.assertTrue(self.bind()("environment_verified"))
        self.assertEqual(self.connect.call_args.args, ("127.0.0.1", 4567))
        local.ssl.create_default_context.assert_called_with(
            cafile=str(self.home / "local.pem")
        )
        for port in ("0", "65536", "443/mcp", "127.0.0.1"):
            os.environ[local.LOCAL_PORT] = port
            self.assertIsNone(self.bind())

    def test_four_gates_use_existing_mcp_and_the_same_reference(self):
        self.conn.getresponse.side_effect = [
            success(done=STEPS[: i + 1]) for i in range(4)
        ]
        for index, event in enumerate(local.STEPS):
            emit = self.bind() if not index else local.reporter(self.work)
            self.assertTrue(emit(event, DIGEST if index == 3 else True))
            method, route, body, headers = self.conn.request.call_args.args
            self.assertEqual((method, route), ("POST", "/mcp"))
            self.assertEqual(headers["Mcp-Name"], local.UPDATE)
            self.assertEqual(headers["Authorization"], "Token fixture$test-only")
            self.assertEqual(
                json.loads(body)["params"]["arguments"],
                {"attemptRef": REF, "reportStep": STEPS[index]},
            )
            self.assertNotIn("test-only", body)
        self.assertEqual(self.conn.request.call_count, 4)

    def test_stale_worker_cannot_change_the_new_attempt(self):
        old = self.bind()
        local.reporter(self.work, setup=True, ref="c" * 64)
        self.assertFalse(old("fit_ready"))
        self.assertEqual(local.evidence(), {"attemptRef": "c" * 64})
        self.connect.assert_not_called()

    def test_lost_reply_retries_same_guarded_call_only_once(self):
        self.conn.getresponse.side_effect = [
            TimeoutError("test-only"),
            success(done=STEPS[:1]),
        ]
        self.assertTrue(self.bind()("environment_verified"))
        first, retry = self.conn.request.call_args_list
        self.assertEqual(first, retry)
        self.connect.side_effect = ConnectionRefusedError("test-only")
        self.assertFalse(local.reporter(self.work)("fit_ready"))
        self.assertEqual(self.connect.call_count, 4)

    def test_redacts_redirect_tool_errors_bad_data_and_wrong_attempt(self):
        for reply in (
            response({}, 302),
            response({}, 401),
            response({"id": 1, "error": {"message": "test-only"}}),
            response(
                {
                    "id": 1,
                    "result": {"isError": True, "content": [{"text": "test-only"}]},
                }
            ),
            response({"id": 1, "result": {"content": []}}),
            success(done=STEPS, ref="c" * 64),
            success(done=[]),
        ):
            self.conn.getresponse.return_value = reply
            self.connect.reset_mock()
            self.assertFalse(self.bind()("environment_verified"))
            self.assertEqual(self.connect.call_count, 1)

    def test_transfer_recovers_only_proven_missing_steps_in_order(self):
        emit = self.bind()
        self.connect.side_effect = TimeoutError("test-only")
        for event in local.STEPS:
            self.assertFalse(
                emit(event, DIGEST if event == "export_test_passed" else True)
            )
        self.connect.side_effect = None
        self.assertFalse(emit.reconcile("c" * 64))
        self.conn.request.assert_not_called()
        self.conn.getresponse.side_effect = [
            success(done=STEPS[:i]) for i in (1, 2, 3, 4, 4)
        ]
        fresh = local.reporter(self.work / "model.pkl")
        self.assertTrue(fresh.reconcile(DIGEST))
        self.assertTrue(fresh.reconcile(DIGEST))
        calls = [
            json.loads(c.args[2])["params"]["arguments"]
            for c in self.conn.request.call_args_list
        ]
        self.assertEqual(
            calls, [{}, *[dict(attemptRef=REF, reportStep=s) for s in STEPS[1:]], {}]
        )

    def test_transfer_never_infers_export_or_switches_attempts(self):
        emit = self.bind()
        self.assertFalse(emit.reconcile(DIGEST))
        self.conn.request.assert_not_called()
        local.save(dict(attemptRef=REF, export_test_passed=DIGEST))
        for reply in (success(), success(step="complete"), success(ref="d" * 64)):
            self.conn.getresponse.return_value = reply
            self.assertFalse(emit.reconcile(DIGEST))
            self.assertEqual(
                self.conn.request.call_args.args[3]["Mcp-Name"], local.STATUS
            )


class FollowTests(unittest.TestCase):
    def follow(self, *replies):
        self.client = Mock()
        self.client.call.side_effect = list(replies)
        return hosted.follow(self.client, REF, "model", "pickle", interval=0, polls=6)

    def test_wait_confirm_and_leave_delivery_to_agent(self):
        complete = status("complete")
        result = self.follow(
            status("wait_for_validation"),
            status("wait_for_diagnostics"),
            status("confirm_schedule"),
            complete,
        )
        self.assertTrue(result["complete"])
        calls = self.client.call.call_args_list
        self.assertEqual(
            [c.args[0] for c in calls], [local.STATUS] * 3 + [local.UPDATE]
        )
        self.assertEqual(
            calls[-1].args[1],
            dict(attemptRef=REF, confirmSchedule=dict(pickleId="pickle")),
        )

    def test_never_assign_or_replace_an_upload(self):
        for step in ("assign_upload", "retry_upload", "complete"):
            self.assertEqual(self.follow(status(step))["nextStep"], step)
            self.client.call.assert_called_once_with(local.STATUS, {})

    def test_reject_changes_failed_diagnostics_or_no_schedule(self):
        for key, value in (("liveScheduled", False), ("diagnostics", "failed")):
            s = status("confirm_schedule")
            s["hosted"][key] = value
            with self.assertRaises(local.Unavailable):
                self.follow(s)
            self.client.call.assert_called_once_with(local.STATUS, {})
        for row in (
            status(ref="other"),
            status(upload="other"),
            dict(status(), model={"id": "other"}),
        ):
            with self.assertRaises(hosted.Changed):
                self.follow(row)
            self.client.call.assert_called_once_with(local.STATUS, {})

    def test_uncertain_confirmation_reads_status_before_retrying(self):
        ready = status("confirm_schedule")
        done = status("complete")
        self.assertEqual(self.follow(ready, local.Interrupted(), done), done)
        self.assertEqual(self.client.call.call_count, 3)
        self.assertEqual(self.follow(ready, local.Interrupted(), ready, done), done)
        self.assertEqual(self.client.call.call_count, 4)
        with self.assertRaises(hosted.Changed):
            self.follow(
                ready, local.Interrupted(), status("confirm_schedule", upload="new")
            )
        with self.assertRaises(local.Unavailable):
            self.follow(ready, local.Interrupted(), ready, local.Interrupted(), ready)
        self.assertEqual(self.client.call.call_count, 5)

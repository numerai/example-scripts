"""Run from the checkout with the onboarding interpreter, no network or credentials."""

import hashlib
from contextlib import redirect_stdout
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import cloudpickle
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/numerai-onboarding/scripts"
    ),
)
sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/numerai-model-upload/scripts"
    ),
)
sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/numerai-walk-forward/scripts"
    ),
)

import download_live as download
import export_walk_forward as package
import parquet_ranges as ranges
import upload_pickle as transfer
import validate_export as export
import verify_environment as env
import prepare_environment as setup

TEST_HEADERS = {
    "NUMERAI_MCP_AUTH": "Token fixture$test-only",
    "NUMERAI_MCP_AUTH_STAGING": "Token staging$test-only",
    "NUMERAI_MCP_AUTH_LOCAL": "Token local$test-only",
    "NUMERAI_MCP_AUTH_PREVIEW": "Token preview$test-only",
}


def run_helper(module, *args, cwd=None):
    return subprocess.run(
        [sys.executable, "-IB", module.__file__, *args],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


class HelpTests(unittest.TestCase):
    def test_help_without_inputs(self):
        for module in (env, setup, export, download, package, transfer):
            with self.subTest(module=module.__name__):
                result = run_helper(module, "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"scripts/{Path(module.__file__).name}", result.stdout)
                self.assertIn("--json", result.stdout)
                self.assertIn("Exit codes", result.stdout)


class EnvironmentTests(unittest.TestCase):
    def test_transitive_and_missing(self):
        lock = [
            {"name": "scikit-learn", "version": "1"},
            {"name": "joblib", "version": "2"},
        ]
        with self.assertRaises(ValueError) as error:
            env.verify(lock, {"joblib": "3"}, ["scikit_learn"])
        self.assertIn("joblib==2", str(error.exception))
        self.assertIn("scikit-learn==1", str(error.exception))
        self.assertEqual(
            env.verify(
                lock, {"joblib": "2", "scikit-learn": "1", "pip": "4"}, ["Scikit.Learn"]
            ),
            2,
        )

    def test_constraints_before_install(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            lock = folder / "poetry.lock"
            dest = folder / "first install.txt"
            pins = [(n, "1.0") for n in env.REQUIRED] + [
                ("python_dateutil", "2.9.0.post0"),
                ("Python.DateUtil", "2.9.0.post0"),
                ("other", "1!1.3+local.4"),
            ]
            lock.write_text(
                "".join(
                    f'[[package]]\nname = "{n}"\nversion = "{v}"\n'
                    for n, v in reversed(pins)
                )
            )
            args = (
                "--python",
                f"{sys.version_info.major}.{sys.version_info.minor}",
                "--lock",
                lock,
                "--write-constraints",
                dest,
                "--json",
            )
            result = run_helper(env, *args, cwd=folder)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertNotIn("model_reloaded", data)
            self.assertNotIn("ok", data)
            self.assertEqual(data["pins"], len(pins) - 1)
            expected = sorted(
                {f"{env.canonical(name)}=={version}" for name, version in pins}
            )
            self.assertEqual(dest.read_text().splitlines(), expected)
            self.assertEqual(run_helper(env, *args).returncode, 0)
            self.assertEqual(dest.read_text().splitlines(), expected)

    def test_constraints_reject_partial_or_ambiguous_lock(self):
        good = [{"name": n, "version": "1.0"} for n in env.REQUIRED]
        for bad in (
            good[:-1],
            good + [{"name": "SCIKIT_learn", "version": "2.0"}],
            good + [{"name": "a", "version": "1.0\n--index-url bad"}],
            good + [{"name": "--extra-index-url", "version": "1"}],
        ):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "constraints.txt"
                output.write_text("prior\n")
                with self.assertRaises(ValueError):
                    env.write_constraints(bad, output)
                self.assertEqual(output.read_text(), "prior\n")

    def test_constraints_preserve_input_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "poetry.lock"
            content = "".join(
                f'[[package]]\nname = "{n}"\nversion = "1"\n' for n in env.REQUIRED
            )
            lock.write_text(content)
            result = run_helper(
                env,
                "--python",
                f"{sys.version_info.major}.{sys.version_info.minor}",
                "--lock",
                lock,
                "--write-constraints",
                lock,
            )
            self.assertEqual(result.returncode, 2)
            self.assertEqual(lock.read_text(), content)

    def test_wrong_python(self):
        result = run_helper(env, "--python", "2.7", "--lock", "unused", "--json")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("interpreter", result.stderr)

    def test_json_and_lock_errors(self):
        python = f"{sys.version_info.major}.{sys.version_info.minor}"
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "hosted pins.lock"
            args = ("--python", python, "--lock", lock, "--json")
            for contents, code in [
                (None, 3),
                ("not TOML", 3),
                ("[[package]]", 3),
                ('[[package]]\nname = "numpy"\nversion = "0"', 1),
            ]:
                with self.subTest(contents=contents):
                    if contents is not None:
                        lock.write_text(contents)
                    result = run_helper(env, *args)
                    self.assertEqual(result.returncode, code, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertTrue(result.stderr)
            lock.write_text(
                "".join(
                    f'[[package]]\nname = "{name}"\nversion = "{version(name)}"\n'
                    for name in env.REQUIRED
                )
            )
            result = run_helper(env, *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["python"], python)
            self.assertEqual(data["matched_pins"], len(env.REQUIRED))
            self.assertTrue(data["model_reloaded"])

    def test_smoke(self):
        env.smoke_test()


class SetupTests(unittest.TestCase):
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    url = f"https://github.com/numerai/numerai-predict/blob/abc1234/py{version}/poetry.lock"

    def test_setup_subprocesses_do_not_inherit_any_mcp_header(self):
        def check_child(*args, **kwargs):
            child = subprocess.check_output(
                [
                    sys.executable,
                    "-IB",
                    "-c",
                    "import os; print(any(k.startswith('NUMERAI_MCP_AUTH') for k in os.environ))",
                ],
                text=True,
            )
            self.assertEqual(child.strip(), "False")
            return {"ok": True}

        args = ["setup", "--python", self.version, "--lock-url", self.url, "--json"]
        with (
            patch.dict(os.environ, TEST_HEADERS),
            patch.object(sys, "argv", args),
            patch.object(setup, "prepare", side_effect=check_child),
            redirect_stdout(io.StringIO()),
        ):
            setup.main()

    def test_setup_rejects_another_source_or_python_before_writing(self):
        for url in (
            self.url.replace("github.com", "github.com.example.org"),
            self.url.replace("https:", "http:"),
            self.url.replace("abc1234", "main"),
            self.url.replace(f"py{self.version}", "py2.7"),
            self.url + "?raw=1",
        ):
            with self.subTest(url=url), tempfile.TemporaryDirectory() as folder:
                result = run_helper(
                    setup, "--python", self.version, "--lock-url", url, cwd=folder
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(list(Path(folder).iterdir()), [])

    def test_setup_leaves_an_unrelated_directory_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / ".onboarding/venv"
            dest.mkdir(parents=True)
            (dest / "keep").write_text("existing work")
            result = run_helper(
                setup, "--python", self.version, "--lock-url", self.url, cwd=folder
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("venv", result.stderr)
            self.assertEqual(list(dest.iterdir()), [dest / "keep"])
            self.assertEqual((dest / "keep").read_text(), "existing work")

    def test_lock_dns_failure_requests_one_permitted_retry_without_installing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            events = []
            with (
                patch.object(setup, "environment", return_value=Path(sys.executable)),
                patch.object(
                    setup.subprocess,
                    "run",
                    side_effect=subprocess.CalledProcessError(6, "curl"),
                ) as run,
                self.assertRaises(OSError) as error,
            ):
                setup.prepare(root, self.version, self.url, emit=events.append)
            message = str(error.exception)
            self.assertIn("DNS", message)
            self.assertIn("network permission", message)
            self.assertIn('sandbox_permissions="require_escalated"', message)
            self.assertIn("shell call itself requests permission", message)
            self.assertIn("justification", message)
            self.assertIn("already granted", message)
            self.assertIn("once", message)
            self.assertIn("denied", message)
            self.assertNotIn(self.url, message)
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][0], "curl")
            self.assertEqual(list(root.iterdir()), [])
            self.assertEqual(events, [])

    def test_other_download_failures_keep_their_curl_error(self):
        for code in (22, 28, 60):
            failure = subprocess.CalledProcessError(code, "curl")
            with (
                self.subTest(code=code),
                patch.object(setup.subprocess, "run", side_effect=failure),
                self.assertRaises(subprocess.CalledProcessError) as error,
            ):
                setup.download(self.url, Path("unused"))
            self.assertIs(error.exception, failure)

    def test_setup_uses_only_verified_lock_and_reuses_it(self):
        version = self.version
        payload = "".join(
            f'[[package]]\nname = "{name}"\nversion = "1.0"\n' for name in env.REQUIRED
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock = root / "abc1234.lock"
            constraints = root / "constraints.txt"
            with patch.object(setup, "download") as download:
                download.side_effect = lambda url, dest: dest.write_text("<html>")
                with self.assertRaises(subprocess.CalledProcessError):
                    setup.prepare_lock(
                        sys.executable, version, self.url, lock, constraints
                    )
                self.assertFalse(lock.exists())
                self.assertFalse(constraints.exists())
                download.side_effect = lambda url, dest: dest.write_text(payload)
                for _ in range(2):
                    setup.prepare_lock(
                        sys.executable, version, self.url, lock, constraints
                    )
                    self.assertEqual(lock.read_text(), payload)
                    self.assertEqual(len(constraints.read_text().splitlines()), 6)
                self.assertEqual(download.call_count, 2)
                self.assertEqual(download.call_args.args[0], self.url + "?raw=1")

    def test_training_action_uses_local_workspace_for_link_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "local-verification.json").write_text("{}")
            fresh = setup.training_action(root)
            self.assertIn("graphql_query", fresh)
            self.assertIn("dataset(filename: $f)", fresh)
            self.assertLess(fresh.index("files.features"), fresh.index("files.train"))
            self.assertFalse((root / "walk-forward").exists())

            (root / "walk-forward").mkdir()
            resume = setup.training_action(root)
            self.assertIn("without URLs first", resume)
            self.assertIn("exit 3", resume)
            self.assertIn("only the missing", resume)
            self.assertNotIn("files.features", resume)
            self.assertEqual(list((root / "walk-forward").iterdir()), [])

    def test_setup_stops_on_failed_install_and_verifies_after_success(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            python = root / "venv/bin/python"
            with (
                patch.object(setup, "environment", return_value=python),
                patch.object(setup, "prepare_lock") as prepare_lock,
                patch.object(setup.subprocess, "run") as run,
            ):
                events = []
                run.side_effect = subprocess.CalledProcessError(1, "pip")
                with self.assertRaises(subprocess.CalledProcessError):
                    setup.prepare(root, self.version, self.url, emit=events.append)
                self.assertEqual(events, [])
                prepare_lock.assert_called_once()
                run.assert_called_once()
                install = run.call_args.args[0]
                self.assertEqual(install[0], python)
                self.assertIn("--require-virtualenv", install)
                self.assertIn(root / "constraints.txt", install)
                self.assertEqual(tuple(install[-len(env.REQUIRED) :]), env.REQUIRED)

                run.reset_mock()
                run.side_effect = None
                run.return_value.stdout = '{"ok":true,"model_reloaded":true}'
                result = setup.prepare(root, self.version, self.url, emit=events.append)
                self.assertEqual(events, ["environment_verified"])
                self.assertTrue(result["ok"])
                self.assertEqual(result["executable"], str(python))
                self.assertIn(
                    ".agents/skills/numerai-walk-forward/SKILL.md", result["next_action"]
                )
                self.assertIn("executable", result["next_action"])
                self.assertIn("graphql_query", result["next_action"])
                self.assertEqual(run.call_count, 2)
                verify = run.call_args.args[0]
                self.assertEqual(verify[0], python)
                self.assertIn("--json", verify)
                self.assertNotIn("--write-constraints", verify)
                run.return_value.stdout = '{"ok":true,"model_reloaded":false}'
                failed = setup.prepare(root, self.version, self.url, emit=events.append)
                self.assertNotIn("next_action", failed)
                self.assertEqual(events, ["environment_verified"])
                run.return_value.stdout = '{"ok":true,"model_reloaded":true}'
                manual = setup.prepare(root, self.version, self.url)
                self.assertEqual(manual["next_action"], result["next_action"])


class Response(io.BytesIO):
    def __init__(self, data, code=200, interval=""):
        super().__init__(data)
        self.status = code
        self.headers = {"Content-Range": interval}


class LiveDownloadTests(unittest.TestCase):
    live = "https://files.invalid/round/v6.0/live.parquet?sig=fixtureTicket%2Babc%3D&k=1&k=2"
    benchmarks = (
        "https://files.invalid/file/fixtureTicket/v6.0/live_benchmark_models.parquet"
    )
    live_arg = ("--live", "v6.0/live.parquet")
    benchmarks_arg = ("--benchmarks", "v6.0/live_benchmark_models.parquet")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        network = patch.object(download, "build_opener")
        self.open = network.start().return_value.open
        self.addCleanup(network.stop)
        delay = patch.object(download.time, "sleep")
        self.sleep = delay.start()
        self.addCleanup(delay.stop)
        stream = io.BytesIO()
        pq.write_table(pa.table({"id": [1, 2]}), stream)
        self.parquet = stream.getvalue()

    def invoke(self, lines, expected=0, flags=None):
        if flags is None:
            flags = self.live_arg + self.benchmarks_arg
        argv = ["--output-dir", str(self.folder), "--json", *flags]
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "stdin", io.StringIO(lines)),
            patch.object(sys, "stdout", stdout),
            patch.object(sys, "stderr", stderr),
        ):
            try:
                code = download.main(argv)
            except SystemExit as exc:
                code = exc.code
        for text in (stdout.getvalue(), stderr.getvalue()):
            self.assertNotIn("fixtureTicket", text)
            self.assertNotIn("https://", text)
        self.assertEqual(code, expected, stderr.getvalue())
        if expected == 2:
            self.assertTrue(stderr.getvalue())
            self.assertFalse(stdout.getvalue())
            return
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["ok"], code == 0)
        self.assertEqual(bool(stderr.getvalue()), code != 0)
        return result

    def test_exact_urls_in_either_order_and_blank_line_terminator(self):
        live = self.live + "&long=" + "a%2Fb%2Bc%3D" * 256
        self.open.side_effect = [Response(self.parquet), Response(self.parquet)]
        result = self.invoke(f"{self.benchmarks}\r\n{live}\r\n\r\n")
        self.assertCountEqual(
            [call.args[0].full_url for call in self.open.call_args_list],
            [self.benchmarks, live],
        )
        self.assertEqual(set(result["files"]), {"live", "liveBenchmarkModels"})
        for key, name in [
            ("live", "live.parquet"),
            ("liveBenchmarkModels", "live_benchmark_models.parquet"),
        ]:
            path = Path(result["files"][key])
            self.assertEqual(path, self.folder.resolve() / name)
            self.assertEqual(path.read_bytes(), self.parquet)
            self.assertEqual(path.stat().st_mode & 0o077, 0)

    def test_reject_bad_pair_before_network(self):
        for bad in (
            "",
            self.benchmarks,
            self.live.replace("https:", "http:"),
            self.live.replace("v6.0", "v5.0"),
            self.live.replace("live.", "train."),
            self.live.replace("files.", "user:fixtureTicket@files."),
            self.live.replace("files.", "[fixtureTicket."),
            self.live + "%z",
            self.live + "#fragment",
            self.live + "\t",
            self.live + "\n" + self.live,
            self.live.replace("/round/", "/https://fixtureTicket/"),
        ):
            with self.subTest(case=bad[:8]):
                self.invoke(f"{self.benchmarks}\n{bad}", 2)
        self.invoke("", 2, [self.live])
        self.invoke("", 2, [])
        self.invoke(self.live, 2, self.benchmarks_arg)
        self.invoke(self.live, 2, ["--live", "../../live.parquet"])
        self.invoke(
            f"{self.live}\n{self.benchmarks.replace('v6.0', 'v5.0')}",
            2,
            self.live_arg + ("--benchmarks", "v5.0/live_benchmark_models.parquet"),
        )
        self.open.assert_not_called()
        self.assertFalse(list(self.folder.iterdir()))

    def test_refuse_echoing_terminal_without_reading_input(self):
        import os

        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        result = subprocess.run(
            [
                sys.executable,
                "-IB",
                download.__file__,
                "--output-dir",
                self.folder,
                *self.live_arg,
            ],
            stdin=slave,
            capture_output=True,
            timeout=5,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("non-echoing", result.stderr)
        self.assertFalse(result.stdout)

    def test_private_terminal_marks_input_without_exposing_links(self):
        import os
        import termios

        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        stream = os.fdopen(slave)
        self.addCleanup(stream.close)
        flags = termios.tcgetattr(stream)
        flags[3] &= ~termios.ECHO
        termios.tcsetattr(stream, termios.TCSANOW, flags)
        os.write(master, (self.live + "\n\n").encode())
        self.open.return_value = Response(self.parquet)
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "stdin", stream),
            patch.object(sys, "stdout", out),
            patch.object(sys, "stderr", err),
        ):
            args = ["--output-dir", str(self.folder), "--json", *self.live_arg]
            self.assertEqual(download.main(args), 0)
        self.assertTrue(json.loads(out.getvalue())["ok"])
        self.assertIn("Private input ready", err.getvalue())
        self.assertIn("Input accepted", err.getvalue())
        self.assertNotIn("fixtureTicket", out.getvalue() + err.getvalue())

    def test_reject_existing_target_without_fetching_either_file(self):
        prior = self.folder / "live.parquet"
        prior.write_bytes(b"prior round")
        self.invoke(f"{self.live}\n{self.benchmarks}", 2)
        self.open.assert_not_called()
        self.assertEqual(prior.read_bytes(), b"prior round")

    def test_only_renew_the_expired_file(self):
        def serve(request, timeout):
            if request.full_url == self.live:
                raise HTTPError(self.live, 403, "fixtureTicket", {}, None)
            return Response(self.parquet)

        self.open.side_effect = serve
        result = self.invoke(f"{self.live}\n{self.benchmarks}", 3)
        self.assertEqual(result["renew"], ["live"])
        self.assertEqual(list(result["files"]), ["liveBenchmarkModels"])
        self.assertFalse((self.folder / "live.parquet").exists())
        peer = Path(result["files"]["liveBenchmarkModels"])
        identity = peer.stat().st_ino
        renewed = self.invoke(self.live + "&new=1", flags=self.live_arg)
        self.assertEqual(list(renewed["files"]), ["live"])
        self.assertEqual(peer.stat().st_ino, identity)
        self.assertEqual(self.open.call_count, 3)
        self.sleep.assert_not_called()

    def test_retry_short_read_and_throttling_without_renewal(self):
        truncated = Response(self.parquet[:-10])
        truncated.headers["Content-Length"] = str(len(self.parquet))
        self.open.side_effect = [
            truncated,
            HTTPError(self.benchmarks, 429, "fixtureTicket", {}, None),
            Response(self.parquet),
        ]
        result = self.invoke(self.benchmarks, flags=self.benchmarks_arg)
        self.assertFalse(result["renew"])
        self.assertEqual(self.open.call_count, 3)
        self.assertEqual(self.sleep.call_count, 2)

    def test_exhausted_network_and_bad_bodies_leave_no_partial_files(self):
        self.open.side_effect = TimeoutError(self.live)
        result = self.invoke(self.live, 4, self.live_arg)
        self.assertEqual(self.open.call_count, 3)
        self.assertEqual(result["retry"], ["live"])
        self.assertEqual(result["renew"], [])
        for error in (
            HTTPError(self.live, 404, "fixtureTicket", {}, None),
            Response(self.live.encode()),
            Response(self.parquet, 206),
        ):
            self.open.side_effect = [error]
            result = self.invoke(self.live, 1, self.live_arg)
            self.assertEqual(result["failed"], ["live"])
            self.assertFalse(list(self.folder.iterdir()))

    def test_size_limit_and_empty_table_leave_no_outputs(self):
        self.open.return_value = Response(self.parquet)
        with patch.object(download, "MAX_BYTES", len(self.parquet) - 1):
            self.invoke(self.live, 1, self.live_arg)
        empty = io.BytesIO()
        pq.write_table(pa.table({"id": []}), empty)
        self.open.return_value = Response(empty.getvalue())
        self.invoke(self.live, 1, self.live_arg)
        self.assertFalse(list(self.folder.iterdir()))

    def test_mixed_failures_keep_independent_recovery_actions(self):
        def serve(request, timeout):
            if request.full_url == self.benchmarks:
                raise HTTPError(self.benchmarks, 401, "fixtureTicket", {}, None)
            raise OSError("fixtureTicket")

        self.open.side_effect = serve
        result = self.invoke(f"{self.live}\n{self.benchmarks}", 3)
        self.assertEqual(result["renew"], ["liveBenchmarkModels"])
        self.assertEqual(result["retry"], ["live"])
        self.assertFalse(result["files"])
        self.assertEqual(self.open.call_count, 4)


class RangeTests(unittest.TestCase):
    url = "https://files.invalid/train?private=example"

    def setUp(self):
        network = patch.object(ranges, "build_opener")
        self.open = network.start().return_value.open
        self.addCleanup(network.stop)

    def test_real_parquet(self):
        # Leave a gap wider than the merge threshold between selected columns.
        table = pa.table(
            {
                "a": np.arange(40000),
                "unused": np.arange(40000),
                "b": np.arange(40000) * 2,
            }
        )
        stream = io.BytesIO()
        pq.write_table(
            table, stream, row_group_size=20000, compression=None, use_dictionary=["a"]
        )
        data = stream.getvalue()
        requested = []

        def serve(request, timeout):
            lo, hi = map(int, request.headers["Range"][6:].split("-"))
            requested.append((lo, hi))
            return Response(data[lo : hi + 1], 206, f"bytes {lo}-{hi}/{len(data)}")

        self.open.side_effect = serve
        source = ranges.TrainingFile(self.url)
        self.assertEqual(requested[0], (0, 0))
        self.assertEqual(source.metadata.num_row_groups, 2)
        self.assertEqual(source.schema, table.schema)
        self.assertEqual(
            source.read_group(1, ["b", "a"]), table.slice(20000).select(["b", "a"])
        )
        self.assertLess(sum(b - a + 1 for a, b in requested), len(data))
        with self.assertRaisesRegex(ValueError, "Unknown columns"):
            source.read_group(0, ["absent"])

    def test_ignored_range_does_not_read_body(self):
        class NoBody(Response):
            def read(self, *args):
                raise AssertionError("Must not read the ignored range")

        self.open.return_value = NoBody(b"")
        with self.assertRaises(ranges.DownloadError):
            ranges.TrainingFile(self.url)

    def test_bad_responses(self):
        for header, data in [
            ("bytes 1-2/10", b"xx"),
            ("bytes 0-1/11", b"xx"),
            ("bytes 0-1/10", b"x"),
        ]:
            self.open.return_value = Response(data, 206, header)
            with self.assertRaises(ranges.DownloadError):
                ranges._fetch(self.url, 0, 2, 10)

    def test_damaged_or_expired_url(self):
        for code in (400, 401, 403):
            self.open.side_effect = HTTPError(
                self.url, code, "private=example", {}, None
            )
            with self.assertRaises(ranges.RefreshURL) as error:
                ranges.read_features(self.url)
            self.assertNotIn("private", str(error.exception))
        self.assertEqual(self.open.call_count, 3)

    @patch.object(ranges.time, "sleep")
    def test_transient_retry(self, sleep):
        catalog = {"feature_sets": {"small": ["a"]}}
        self.open.side_effect = [TimeoutError(), Response(json.dumps(catalog).encode())]
        self.assertEqual(ranges.read_features(self.url), catalog)
        sleep.assert_called_once()

    def test_long_url_is_forwarded_intact(self):
        url = self.url + "&value=" + "a%2Fb%2Bc%3D" * 256
        self.open.return_value = Response(b'{"feature_sets":{"small":["f"]}}')
        ranges.read_features(url)
        self.assertEqual(self.open.call_args.args[0].full_url, url)

    def test_swapped_inputs(self):
        with self.assertRaises(ranges.DownloadError):
            ranges.read_features("https://files.invalid/train.parquet")
        self.open.assert_not_called()

    def test_no_insecure_urls(self):
        with self.assertRaises(ranges.RefreshURL):
            ranges.TrainingFile("http://files.invalid/")
        self.open.assert_not_called()


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"feature": [0.1, 0.2]}, index=["a", "b"])

    def test_signatures(self):
        def one(x):
            return x.rename(columns={"feature": "prediction"})

        def two(x, y):
            return one(x)

        def four(x, y, model=None, features=None):
            return one(x)

        for fn in (one, two):
            self.assertEqual(export.validate(fn, self.frame, self.frame), 2)
        with self.assertRaisesRegex(ValueError, "positional"):
            export.validate(four, self.frame, self.frame)

    def test_invalid_outputs(self):
        for values in (
            [0.0, np.nan],
            [0.0, np.inf],
            [0.0, 1.1],
            [-0.1, 1.0],
            ["0", "1"],
            [False, True],
        ):
            frame = pd.DataFrame({"prediction": values}, index=self.frame.index)
            with self.assertRaises(ValueError):
                export.validate(lambda x: x, frame, None)
        for fn in (
            lambda x: x,
            lambda x: np.ones(2),
            lambda x: pd.DataFrame({"prediction": [0, 1]}, index=x.index[::-1]),
        ):
            with self.assertRaises(ValueError):
                export.validate(fn, self.frame, None)

    def test_empty_and_duplicate_live_inputs(self):
        for frame in (self.frame.iloc[:0], self.frame.set_axis(["a", "a"])):
            with self.assertRaisesRegex(ValueError, "unique index"):
                export.validate(lambda x: x, frame, None)

    def test_budget_exceeded(self):
        def predict(x):
            return x.rename(columns={"feature": "prediction"})

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            model = folder / "model.pkl"
            model.write_bytes(cloudpickle.dumps(predict))
            live = folder / "live.parquet"
            self.frame.to_parquet(live)
            for limit in ["MEMORY_MB", "SECONDS"]:
                with (
                    patch.object(export, limit, 0),
                    self.assertRaisesRegex(export.BudgetExceeded, "Stay below"),
                ):
                    export.check(model, live, live)

    def test_isolated_reload(self):
        def predict(x, b):
            import os
            import sys
            from pathlib import Path

            if any(k.startswith("NUMERAI_MCP_AUTH") for k in os.environ):
                raise RuntimeError("Inherited reporter credentials")
            if not sys.flags.isolated or Path("repository_marker").exists():
                raise RuntimeError("Inherited the caller's environment")
            print("model progress")
            os.write(1, b"native progress\n")
            return x.rename(columns={"feature": "prediction"})

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "repository_marker").touch()
            (folder / "my model.pkl").write_bytes(cloudpickle.dumps(predict))
            self.frame.to_parquet(folder / "live.parquet")
            files = ("my model.pkl", "live.parquet", "live.parquet")
            run = run_helper(export, *files, cwd=folder)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("2 predictions", run.stdout)
            with patch.dict(os.environ, TEST_HEADERS):
                run = run_helper(export, *files, "--json", cwd=folder)
            self.assertNotIn("Progress unavailable", run.stderr)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("model progress", run.stderr)
            self.assertIn("native progress", run.stderr)
            result = json.loads(run.stdout)
            self.assertTrue(result["ok"])
            self.assertEqual(result["predictions"], 2)
            expected = hashlib.sha256(
                (folder / "my model.pkl").read_bytes()
            ).hexdigest()
            self.assertEqual(result["sha256"], expected)
            self.assertGreater(result["elapsed_seconds"], 0)
            self.assertGreater(result["peak_memory_mb"], 0)

    def test_export_failure_codes(self):
        def no_result(x):
            raise SystemExit(0)

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.pkl"
            live = Path(directory) / "live.parquet"
            self.frame.to_parquet(live)
            for predict, code in [(None, 3), (lambda x: x, 1), (no_result, 1)]:
                with self.subTest(predict=predict):
                    if predict is not None:
                        model.write_bytes(cloudpickle.dumps(predict))
                    run = run_helper(export, model, live, live, "--json")
                    self.assertEqual(run.returncode, code, run.stderr)
                    self.assertEqual(run.stdout, "")
                    self.assertTrue(run.stderr)


class UploadTests(unittest.TestCase):
    url = "https://upload.invalid:443/path%2Fmodel.pkl?sig=dummy%2B%2f==&x=1&x=2"

    def test_quoted_heredoc_preserves_query_and_reports_no_link(self):
        url = self.url.replace("path%2Fmodel.pkl", "slot/model-B%2B1.pkl") + (
            "&filename=model-A.pkl&literal=$HOME%2B%2F"
        )
        lines = subprocess.check_output(
            ["/bin/sh", "-c", f"cat <<'NUMERAI_UPLOAD'\n{url}\nNUMERAI_UPLOAD\n"],
            text=True,
            timeout=5,
        )
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tested model.pkl"
            model.write_bytes(b"validated")
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            with (
                patch.object(
                    sys,
                    "argv",
                    [transfer.__file__, str(model), "--sha256", digest, "--json"],
                ),
                patch.object(sys, "stdin", io.StringIO(lines)),
                patch.object(sys, "stdout", io.StringIO()) as output,
                patch.object(sys, "stderr", io.StringIO()) as errors,
                patch.object(transfer, "upload", return_value="uploaded") as send,
            ):
                self.assertEqual(transfer.main(), 0)
            send.assert_called_once_with(
                ("upload.invalid", 443, url.split(":443")[1]), b"validated"
            )
            self.assertEqual(
                json.loads(output.getvalue()),
                {"ok": True, "status": "uploaded", "filename": "model-B+1.pkl"},
            )
            self.assertEqual(errors.getvalue(), "")
            self.assertEqual(list(Path(tmp).iterdir()), [model])

    def test_signed_path_and_exact_bytes(self):
        dest = transfer.destination(io.StringIO(self.url + "\n\n"))
        self.assertEqual(
            dest, ("upload.invalid", 443, "/path%2Fmodel.pkl?sig=dummy%2B%2f==&x=1&x=2")
        )
        with patch.object(transfer, "HTTPSConnection") as conn:
            client = conn.return_value
            client.getresponse.return_value.__enter__.return_value.status = 200
            self.assertEqual(transfer.upload(dest, b"tested bytes"), "uploaded")
            client.request.assert_called_once_with(
                "PUT",
                dest[2],
                body=b"tested bytes",
                headers={"Content-Type": "application/octet-stream"},
            )

    def test_bad_url_or_changed_file_never_sent(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(transfer, "HTTPSConnection") as conn,
        ):
            model = Path(tmp) / "my file.pkl"
            model.write_bytes(b"changed")
            args = [
                transfer.__file__,
                str(model),
                "--sha256",
                hashlib.sha256(b"validated").hexdigest(),
            ]
            for value in [
                self.url,
                self.url + "\n" + self.url,
                self.url.replace("https", "http"),
                self.url + "#part",
                self.url + " bad",
                self.url.replace("model.pkl", ""),
                self.url.replace("model.pkl", "bad%0Aname.pkl"),
                self.url.replace("upload.", "user@upload."),
            ]:
                logs = io.StringIO()
                with (
                    self.subTest(value=value),
                    patch.object(sys, "argv", args),
                    patch.object(sys, "stdin", io.StringIO(value)),
                    patch.object(sys, "stderr", logs),
                    self.assertRaises(SystemExit) as err,
                ):
                    transfer.main()
                self.assertNotRegex(
                    str(err.exception) + logs.getvalue(),
                    "dummy|upload.invalid|https://",
                )
                if value == self.url:
                    self.assertIn("Validate again", str(err.exception))
                else:
                    self.assertEqual(err.exception.code, 2)
            conn.assert_not_called()

    def test_response_status_no_redirects_or_retries(self):
        target = transfer.destination(io.StringIO(self.url))
        for code, body, expected in [
            (307, b"", "failed"),
            (403, b"AccessDenied", "failed"),
            (403, b"<Message>Request has expired</Message>", "expired"),
            (400, b"<Code>ExpiredToken</Code>", "expired"),
            (500, b"", "uncertain"),
        ]:
            with (
                self.subTest(code=code),
                patch.object(transfer, "HTTPSConnection") as conn,
            ):
                client = conn.return_value
                resp = client.getresponse.return_value.__enter__.return_value
                resp.status, resp.read.return_value = code, body
                self.assertEqual(transfer.upload(target, b"tested"), expected)
                client.request.assert_called_once()

    def test_connection_failure_and_lost_reply(self):
        for operation, expected in [
            ("connect", "failed"),
            ("getresponse", "uncertain"),
        ]:
            with patch.object(transfer, "HTTPSConnection") as conn:
                client = conn.return_value
                getattr(client, operation).side_effect = TimeoutError(self.url)
                self.assertEqual(
                    transfer.upload(
                        transfer.destination(io.StringIO(self.url)), b"tested"
                    ),
                    expected,
                )
                self.assertEqual(
                    client.request.call_count, int(operation == "getresponse")
                )
                client.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()

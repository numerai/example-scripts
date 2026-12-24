"""Offline integration tests with a real LightGBM booster and synthetic row groups."""

import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/numerai-walk-forward/scripts"
    ),
)
sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/numerai-model-upload/scripts"
    ),
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".agents/skills"))
import _numerai_milestones as milestones
import export_walk_forward as exporter
import train
import training_data as data

SCRIPTS = Path(train.__file__).resolve().parent
SOURCE = {
    "version": "6.0",
    "features": "v6.0/features.json",
    "train": "v6.0/train.parquet",
}
FEATURES = "https://example.invalid/snapshot/v6.0/features.json?sig=private%2B+%2f=="
TRAIN = "https://example.invalid/v6.0/train.parquet?x=/v6.0/features.json&x=private"


class PrivateInputTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "openpty"), "Requires a pseudo-terminal")
    def test_visible_terminal_rejected_before_reading(self):
        import termios

        with tempfile.TemporaryDirectory() as workspace:
            cmd = [sys.executable, "-IB", str(SCRIPTS / "train.py"), "--urls-stdin"]
            cmd.extend(["--workspace", workspace])
            for name, value in SOURCE.items():
                cmd.extend(["--" + name, value])
            master, slave = os.openpty()
            try:
                self.assertTrue(termios.tcgetattr(slave)[3] & termios.ECHO)
                result = subprocess.run(
                    cmd,
                    stdin=slave,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
            finally:
                os.close(slave)
                os.close(master)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("Input is visible", result.stderr)
            self.assertFalse(result.stdout)

    def test_exact_paths_and_unchanged_queries(self):
        expected = {"features": FEATURES, "train": TRAIN}
        for payload in (
            f"{FEATURES}\n{TRAIN}\n",
            f"{TRAIN}\r\n{FEATURES}",
            "\n" + json.dumps(expected, indent=2),
        ):
            self.assertEqual(data.read_urls(io.StringIO(payload), SOURCE), expected)

    def test_single_file_and_legacy_object(self):
        # Some providers put the access ticket in the path.
        local = "https://127.0.0.1:12345/file/private/v6.0/train.parquet"
        for key, url in (("features", FEATURES), ("train", TRAIN), ("train", local)):
            for payload in (url, url + "\n", json.dumps({key: url})):
                self.assertEqual(
                    data.read_urls(io.StringIO(payload), SOURCE), {key: url}
                )

    def test_open_stream_stops_at_blank_line(self):
        def lines():
            yield TRAIN + "\n"
            yield "\n"
            self.fail("Waited for EOF after the URL batch")

        self.assertEqual(data.read_urls(lines(), SOURCE), {"train": TRAIN})

    def test_reject_bad_input_without_disclosing_it(self):
        for payload in (
            "",
            "private",
            TRAIN.replace("https:", "http:"),
            TRAIN.replace("example.invalid", ""),
            TRAIN.replace("example.invalid", "private@example.invalid"),
            TRAIN.replace("example.invalid", "host:private"),
            TRAIN.replace("example.invalid", "[private"),
            TRAIN.replace("v6.0/train", "other-v6.0/train"),
            TRAIN.replace("train.parquet", "live.parquet"),
            TRAIN.replace("train.parquet", "train.parquet.tmp"),
            TRAIN + "#private",
            TRAIN + "%zz",
            TRAIN + "\t",
            " " + TRAIN,
            TRAIN + " " + FEATURES,
            FEATURES.split("?")[0] + "," + TRAIN,
            TRAIN + "\n" + TRAIN + "2",
            FEATURES + "\n" + TRAIN + "\n" + FEATURES,
            '{"private":',
            '{"features": "' + FEATURES + '", "features": "' + FEATURES + '"}',
            json.dumps({"features": TRAIN}),
            json.dumps({"private": TRAIN}),
            json.dumps({"train": [TRAIN]}),
            json.dumps([TRAIN]),
        ):
            with self.assertRaises(ValueError) as err:
                data.read_urls(io.StringIO(payload), SOURCE)
            self.assertNotRegex(str(err.exception), "private|https|example.invalid")

    def test_ambiguous_hosted_paths(self):
        source = dict(SOURCE, features="train.parquet")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            data.read_urls(io.StringIO(TRAIN), source)


class TrainerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "walk-forward/model"
        self.cache = self.root / "walk-forward/data"
        self.source = SOURCE
        self.urls = data.read_urls(io.StringIO(f"{TRAIN}\n{FEATURES}"), self.source)
        rng = np.random.default_rng(7)
        x = rng.normal(size=4800)
        y = x + rng.normal(size=len(x))
        y[0] = np.nan
        table = pa.table(
            dict(
                date=pd.bdate_range("2024-01-01", periods=48).repeat(100),
                feature_x=x,
                feature_y=rng.normal(size=len(x)),
                feature_text=["a"] * len(x),
                target=y,
                target_x_2=y,
                target_other_5=x,
            )
        )
        pq.write_table(table, self.root / "source.parquet", row_group_size=600)
        remote = pq.ParquetFile(self.root / "source.parquet")
        self.addCleanup(remote.close)
        self.calls = []

        def read(i, columns):
            self.calls.append(i)
            return remote.read_row_group(i, columns)

        class Reader:
            schema = remote.schema_arrow
            metadata = remote.metadata
            read_group = staticmethod(read)

        self.reader = Reader()
        catalog = {
            "feature_sets": {"small": ["feature_y", "feature_text", "feature_x"]},
            "targets": ["target", "target_x_2", "target_other_5"],
        }
        self.enterContext(patch.object(data, "read_features", return_value=catalog))
        self.enterContext(patch.object(data, "TrainingFile", return_value=self.reader))
        self.enterContext(patch.dict(train.PARAMS, num_threads=1))

    def test_standalone_export(self):
        result = train.run(self.root, self.source, self.urls)
        dest = self.root / "standalone model.pkl"
        exporter.export(Path(result["checkpoint"]), dest)
        raw = train.lgb.Booster(model_file=result["model"])
        live = pd.read_parquet(self.root / "source.parquet").iloc[:100].copy()
        live.index = pd.Index([f"stock-{i}" for i in range(len(live))])
        scores = raw.predict(live[raw.feature_name()], num_threads=1)
        expected = (
            pd.Series(scores, index=live.index).rank(pct=True).to_frame("prediction")
        )
        Path(result["model"]).unlink()
        payload = dest.read_bytes()
        self.assertFalse(
            os.fsencode(Path(exporter.__file__).parent) in payload,
            "The uploaded model contains the local exporter directory.",
        )
        fn = pickle.loads(payload)
        pd.testing.assert_frame_equal(fn(live, None), expected)

    def test_bad_checkpoint_preserves_prior_export(self):
        result = train.run(self.root, self.source, self.urls)
        checkpoint = Path(result["checkpoint"])
        original = json.loads(checkpoint.read_text())
        dest = self.root / "model.pkl"
        dest.write_bytes(b"prior")
        for field, bad in [
            ("completed", 4),
            ("sha256", "wrong"),
            ("trees", 1),
            ("features", ["feature_x", "feature_y"]),
            ("preprocessing", "scale"),
        ]:
            with self.subTest(field=field):
                changed = dict(original, settings=original["settings"].copy())
                table = changed if field in changed else changed["settings"]
                table[field] = bad
                checkpoint.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    exporter.export(checkpoint, dest)
                self.assertEqual(dest.read_bytes(), b"prior")

    def test_training_updates_follow_saved_work_and_skip_replay(self):
        published = []

        class Progress(io.StringIO):
            def write(stream, text):
                if text == "data.ready":
                    published.append(text)
                if text.startswith("Trained on"):
                    state = json.loads((self.model / "checkpoint.json").read_text())
                    n = state["completed"]
                    self.assertTrue((self.model / f"fit-{n}.json").is_file())
                    self.assertEqual(text, f"Trained on {n} of 8 batches.")
                    published.append(n)
                return super().write(text)

        with patch.object(sys, "stderr", Progress()):
            result = train.run(self.root, self.source, self.urls)
            self.assertEqual(published, ["data.ready", 3, 5, 8])
            self.assertTrue(result["verified_from"])
            published.clear()
            self.assertEqual(train.run(self.root, self.source, {}), result)
            self.assertEqual(published, ["data.ready"])

            published.clear()
            current = self.model / "checkpoint.json"
            current.write_bytes((self.model / "fit-4.json").read_bytes())
            self.assertEqual(train.run(self.root, self.source, {}), result)
            self.assertEqual(published, ["data.ready", 5, 8])

    def test_callbacks_only_for_verified_work_on_train_and_resume(self):
        events = []
        for urls in (self.urls, {}):
            with patch.object(sys, "stderr", io.StringIO()):
                result = train.run(self.root, self.source, urls, emit=events.append)
            self.assertTrue(result["verified_from"])
            self.assertEqual(events, ["fit_ready", "training_verified"])
            events.clear()
        (self.model / "model-8.txt").write_text("corrupt")
        with self.assertRaises(ValueError):
            train.run(self.root, self.source, {}, emit=events.append)
        self.assertEqual(events, [])

    def test_training_continues_when_the_reporter_is_offline(self):
        workspace = self.root / ".onboarding"
        workspace.mkdir()
        ref = "a" * 64
        client = milestones.Client("127.0.0.1", 1234, "unused", None)
        with (
            patch.object(milestones, "ROOT", workspace.resolve()),
            patch.object(
                milestones.http.client,
                "HTTPSConnection",
                side_effect=ConnectionRefusedError,
            ),
            patch.object(sys, "stderr", io.StringIO()) as output,
        ):
            milestones.save({"attemptRef": ref})
            emit = milestones.Reporter(client, ref)
            trained = train.run(workspace, self.source, self.urls, emit=emit)
            self.assertEqual(output.getvalue().count(milestones.UNAVAILABLE), 2)
            self.assertEqual(trained["verified_from"], 4)
            self.assertEqual(train.run(workspace, self.source, {}), trained)

    def test_recovery_failure_never_reports_a_verified_model(self):
        events = []
        with (
            patch.object(train, "verify", side_effect=ValueError("bad recovery")),
            patch.object(sys, "stderr", io.StringIO()),
            self.assertRaisesRegex(ValueError, "bad recovery"),
        ):
            train.run(self.root, self.source, self.urls, emit=events.append)
        self.assertEqual(events, ["fit_ready"])

    def test_ready_signal_precedes_the_first_fit(self):
        events = []
        with (
            patch.object(train.lgb, "train", side_effect=MemoryError),
            patch.object(sys, "stderr", io.StringIO()) as output,
            self.assertRaises(MemoryError),
        ):
            train.run(self.root, self.source, self.urls, emit=events.append)
        self.assertEqual(events, ["fit_ready"])
        self.assertEqual(output.getvalue().splitlines(), ["data.ready"])

    def test_no_ready_signal_without_a_usable_first_window(self):
        events = []
        read = self.reader.read_group

        def unlabeled(index, columns):
            table = read(index, columns)
            missing = pa.nulls(len(table), type=table["target"].type)
            return table.set_column(columns.index("target"), "target", missing)

        with (
            patch.object(self.reader, "read_group", side_effect=unlabeled),
            patch.object(sys, "stderr", io.StringIO()) as output,
            self.assertRaisesRegex(ValueError, "No labeled rows in fit 3"),
        ):
            train.run(self.root, self.source, self.urls, emit=events.append)
        self.assertEqual(events, [])
        self.assertNotIn("data.ready", output.getvalue())

    def test_resume_and_completed_run(self):
        result = train.run(self.root, self.source, self.urls)
        self.assertEqual(result["verified_from"], 4)
        self.assertEqual(result["trees"], 550)
        self.assertEqual(result["scored_dates"], 20)
        current = self.model / "checkpoint.json"
        final = json.loads(current.read_text())
        self.assertEqual(final["settings"]["features"], ["feature_y", "feature_x"])
        self.assertEqual(final["settings"]["horizon"], 2)
        self.assertEqual(final["history"][0]["scores"], {})
        self.assertEqual(final["history"][1]["first_score"], "2024-01-29")
        # Simulate a crash with newer unreferenced models still present.
        current.write_bytes((self.model / "fit-4.json").read_bytes())
        with patch.object(data, "TrainingFile", side_effect=AssertionError):
            resumed = train.run(self.root, self.source, {})
            self.assertEqual(resumed, result)
            self.assertEqual(json.loads(current.read_text()), final)
            with patch.object(train.lgb, "train", side_effect=AssertionError):
                self.assertEqual(train.run(self.root, self.source, {}), result)
        with patch.dict(train.PARAMS, learning_rate=0.1):
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                train.run(self.root, self.source, {})
        current.write_text(json.dumps({**final, "history": []}))
        with self.assertRaisesRegex(ValueError, "does not match"):
            train.run(self.root, self.source, {})

    def test_request_only_the_missing_or_expired_file(self):
        with self.assertRaisesRegex(data.RefreshURL, "^features$"):
            train.run(self.root, self.source, {"train": TRAIN})
        with (
            patch.object(data, "read_features", side_effect=data.RefreshURL("private")),
            self.assertRaisesRegex(data.RefreshURL, "^features$"),
        ):
            train.run(self.root, self.source, self.urls)
        data.TrainingFile.assert_not_called()
        with self.assertRaisesRegex(data.RefreshURL, "^train$"):
            train.run(self.root, self.source, {"features": FEATURES})
        data.read_features.assert_called_once_with(FEATURES)
        train.run(self.root, self.source, {"train": TRAIN})
        data.read_features.assert_called_once()
        data.TrainingFile.assert_called_once_with(TRAIN)
        self.assertNotIn("private", (self.cache / "manifest.json").read_text())
        self.assertNotIn("private", (self.model / "checkpoint.json").read_text())

    def test_expiry_and_corrupt_group(self):
        read = self.reader.read_group

        def expire(index, cols):
            if index == 4:
                raise data.RefreshURL("private")
            return read(index, cols)

        with (
            patch.object(self.reader, "read_group", side_effect=expire),
            patch.object(sys, "stderr", io.StringIO()) as output,
            self.assertRaisesRegex(data.RefreshURL, "^train$"),
        ):
            train.run(self.root, self.source, self.urls)
        self.assertEqual(
            output.getvalue().splitlines(), ["data.ready", "Trained on 3 of 8 batches."]
        )
        self.assertEqual(self.calls, [0, 1, 2, 3])
        self.assertEqual(
            json.loads((self.model / "checkpoint.json").read_text())["completed"], 4
        )
        (self.cache / "group-2.parquet").write_bytes(b"corrupt")
        self.calls.clear()
        renewed = TRAIN + "&renewed=1"
        result = train.run(
            self.root, self.source, data.read_urls(io.StringIO(renewed), self.source)
        )
        data.read_features.assert_called_once_with(FEATURES)
        data.TrainingFile.assert_called_with(renewed)
        self.assertEqual(self.calls, [1, 4, 5, 6, 7])
        self.assertEqual(result["scored_dates"], 20)

    def test_prediction_change_even_with_unchanged_scores(self):
        # A last-fit regression cannot be detected by comparing pre-fit scores.
        result = train.run(self.root, self.source, self.urls)
        settings = json.loads(Path(result["checkpoint"]).read_text())["settings"]
        paths = [self.cache / f"group-{i}.parquet" for i in range(1, 9)]
        booster, history, _ = train.reopen(self.model, settings, paths)
        with patch.object(booster, "predict", return_value=np.zeros(600)):
            with self.assertRaisesRegex(ValueError, "predictions"):
                train.verify(self.model, settings, paths, booster, history)

    def test_horizon(self):
        table = pa.table(
            {"target": [0.0, None], "a_5": [0.0, None], "b_10": [0.0, None]}
        )
        self.assertEqual(data.horizon(table, ["a_5", "b_10", "missing_20"])[0], 20)
        with self.assertRaises(ValueError):
            data.horizon(table, ["unknown"])

    def test_split_date(self):
        paths = [self.root / "a", self.root / "b"]
        for path, dates in zip(
            paths, [["2020-01-01", "2020-01-02"], ["2020-01-02", "2020-01-03"]]
        ):
            pq.write_table(pa.table(dict(date=dates, target=[1, 2])), path)
        frames = list(train.frames(paths, 0, [None, None]))
        self.assertEqual([len(f) for _, f in frames], [1, 3])
        self.assertEqual(frames[1][1].date.nunique(), 2)

    def test_cli_private_input(self):
        cmd = [
            sys.executable,
            "-IB",
            str(SCRIPTS / "train.py"),
            "--workspace",
            str(self.root),
            "--json",
        ]
        for name, value in self.source.items():
            cmd.extend(["--" + name, value])

        def invoke(payload=None):
            return subprocess.run(
                cmd if payload is None else cmd + ["--urls-stdin"],
                input=payload,
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

        result = invoke()
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("features,train", result.stderr)
        self.assertIn("files.features", result.stderr)
        self.assertIn("files.train", result.stderr)
        self.assertFalse(result.stdout)
        missing = invoke(TRAIN + "\n")
        self.assertEqual(missing.returncode, 3)
        self.assertIn("URL for features only", missing.stderr)
        self.assertIn("files.features", missing.stderr)
        self.assertNotIn("files.train", missing.stderr)
        for error in (result.stderr, missing.stderr):
            self.assertIn("graphql_query", error)
            self.assertIn("dataset(filename: $f)", error)
            self.assertLess(error.index("--urls-stdin"), error.index("Request dataset"))
            self.assertIn("non-echoing", error)
            self.assertNotIn("Private input ready", error)
        self.assertNotRegex(missing.stdout + missing.stderr, "private|https://")
        bad = invoke(json.dumps({"features": "invalid-url?secret=private"}))
        self.assertEqual(bad.returncode, 2)
        self.assertIn("HTTPS", bad.stderr)
        self.assertNotIn("private", bad.stdout + bad.stderr)
        self.assertFalse(any(p.name == "checkpoint.json" for p in self.root.rglob("*")))


if __name__ == "__main__":
    unittest.main()

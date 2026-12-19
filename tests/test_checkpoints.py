"""Interrupt the real pipeline with offline, scripted replies and compare with a clean run."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from test_decision import SMALL, assess, audit, evidence, row
from test_decision import verdict as choice
from test_purification import Model, blind, check, item, page, reviews, verdict

import batch_detect
import detect
from science_image.checkpoints import Checkpoints, save_report
from science_image.pipeline import run
from science_image.views import ImageViews


class ResumeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "输入.png"
        Image.new("RGB", (100, 80), "white").save(self.path)
        self.views = ImageViews(self.path, profile="paper")
        self.sha = self.views.info["sha256"]

    def store(self, **settings):
        return Checkpoints(self.root, self.sha, settings)

    def interrupt(self, replies, **options):
        state = self.store()
        with self.assertRaises(StopIteration):
            run(self.views, Model(replies), checkpoint=state, **options)
        self.assertIsNone(self.store().completed())
        return state.path

    @staticmethod
    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_page_agent_and_failed_format_do_not_become_fake_results(self):
        first = page(item(1), more=True)
        root = self.interrupt([first])
        self.assertFalse((root / "agent_encoding.json").exists())
        model = Model([page(item(2)), {}, {}])
        with self.assertRaisesRegex(ValueError, "连续两次"):
            run(self.views, model, checkpoint=self.store())
        self.assertIn("继续核对", model.prompts[0])
        agent = self.load(root / "agent_encoding.json")
        self.assertEqual([e["id"] for e in agent["candidates"]], ["E1", "E2"])
        self.assertEqual(agent["candidates"][1]["finding"], item(2)["finding"])
        self.assertFalse((root / "agent_connections.json").exists())
        model = Model(
            [page(), page(), page(), reviews(check("E1"), check("E2")), verdict("E1")]
        )
        report = run(self.views, model, checkpoint=self.store())
        self.assertEqual(len(model.prompts), 5)
        self.assertEqual(report["calls"], 7)
        self.assertEqual(self.store().completed()["verdict"], verdict("E1"))

    def test_resume_partial_batch_preserves_rewards_and_original_ids(self):
        ids = [f"E{n}" for n in range(1, 8)]
        replies = [
            page(*(item(n) for n in range(1, 8))),
            page(),
            page(),
            page(),
            blind(*ids[:6]),
            blind("E7"),
            reviews(*(check(k) for k in ids[:6])),
            reviews(check("E7", alternative_status="unresolved")),
            blind("E7"),
            reviews(check("E7", alternative_status="explains")),
            verdict("E1"),
        ]
        root = self.interrupt(replies[:7], purify=True)
        self.assertFalse((root / "purification_round_0.json").exists())
        self.interrupt(replies[7:8], purify=True)
        first = self.load(root / "purification_round_0.json")
        self.assertEqual(first["event"]["pending"], ["E7"])
        self.assertEqual(set(first["rewards"]), set(ids))
        self.interrupt(replies[8:10], purify=True)
        second = self.load(root / "purification_round_1.json")
        self.assertEqual(second["history"]["E7"]["resolution_reward"], 1)
        self.assertEqual(second["event"]["decisions"]["E7"], "drop")
        self.assertIn("components", second["decisions"]["E7"])
        with patch(
            "science_image.purification.purifier.measure_role",
            side_effect=AssertionError,
        ):
            actual = run(
                self.views, Model(replies[10:]), purify=True, checkpoint=self.store()
            )
        expected = run(self.views, Model(replies), purify=True)
        for report in (actual, expected):
            report.pop("seconds")
        self.assertEqual(actual, expected)

    def test_duplicate_penalty_and_unsure_are_saved_before_feedback(self):
        shared = item(1, box1000=[0, 0, 200, 200])
        replies = [
            page(shared, item(2)),
            page(shared),
            page(),
            page(),
            blind("E1", "E2"),
            blind("E3"),
            reviews(check("E1"), check("E2", status="unsure"), check("E3")),
        ]
        root = self.interrupt(replies, purify=True)
        first = self.load(root / "purification_round_0.json")
        self.assertEqual(first["rewards"]["E3"], 0.8)
        self.assertEqual(first["decisions"]["E3"]["duplicate_of"], "E1")
        self.assertEqual(first["history"]["E3"]["assessment"]["reward"], 1.0)
        self.assertEqual(first["event"]["pending"], ["E2"])

    def test_restore_enhanced_judge_and_trace(self):
        replies = [*evidence(row("E1")), audit(assess("E1")), choice("E1")]
        options = {"decision_options": SMALL, "trace_tools": True}
        root = self.interrupt(replies[:-1], **options)
        self.assertTrue((root / "generation_trace.json").exists())
        with patch(
            "science_image.generation_trace.measure", side_effect=AssertionError
        ):
            report = run(
                self.views, Model(replies[-1:]), checkpoint=self.store(), **options
            )
        self.assertEqual(report["decision"]["reward"]["score"], 1)
        self.assertEqual(
            self.load(root / "decision.json")["decision"], report["decision"]
        )
        self.assertEqual(len(report["inspections"]), 5)

    def test_round_three_preserves_resolver_cases_and_graph(self):
        replies = [
            *evidence(row("E1", links={"E2": "conflict"}), row("E2"), row("E3")),
            {"conflicts": [{"id": "C1", "impact": "critical", "reason": "复查"}]},
            blind("E1", "E2"),
            reviews(check("E1"), check("E2", alternative_status="explains")),
            audit(assess("E1"), assess("E3")),
            choice("E1"),
        ]
        options = {"decision_options": SMALL, "feedback_rounds": 0}
        root = self.interrupt(replies[:-2], **options)
        self.assertTrue((root / "purification_round_3.json").exists())
        actual = run(
            self.views, Model(replies[-2:]), checkpoint=self.store(), **options
        )
        clean = run(self.views, Model(replies), **options)
        for key in ("purification", "decision", "reviews", "calls"):
            self.assertEqual(actual[key], clean[key])

    def test_corruption_falls_back_to_verified_call_and_invalidates_changed_suffix(
        self,
    ):
        root = self.interrupt([page(item(1)), page()])
        file = root / "agent_encoding.json"
        file.write_text("{", encoding="utf-8")
        self.interrupt([])
        self.assertEqual(
            self.load(file)["candidates"][0]["finding"], item(1)["finding"]
        )
        file.unlink()
        for f in (root / "calls").glob("*.json"):
            if self.load(f)["stage"] == "数据与视觉编码":
                f.write_text("null", encoding="utf-8")
        model = Model([page(item(5)), page(item(6))])
        with self.assertRaises(StopIteration):
            run(self.views, model, checkpoint=self.store())
        self.assertEqual(
            self.load(root / "agent_connections.json")["candidates"][0]["finding"],
            item(6)["finding"],
        )

    def test_cli_skips_complete_fresh_and_different_settings(self):
        out = self.root / "结果.json"
        args = [
            "detect.py",
            str(self.path),
            "--out",
            str(out),
            "--decision",
            "enhanced",
            "--policy",
            "legacy",  # fixed four-call baseline, adaptive routing has a separate resume test
        ]
        with (
            redirect_stderr(io.StringIO()),
            redirect_stdout(io.StringIO()),
            patch.object(sys, "argv", args),
        ):
            with patch.object(detect, "LocalModel", return_value=Model([page()] * 4)):
                self.assertEqual(detect.main(), 0)
            out.unlink()
            with patch.object(detect, "LocalModel", side_effect=AssertionError):
                self.assertEqual(detect.main(), 0)
            self.assertEqual(self.load(out)["verdict"]["label"], "uncertain")
            for flags in (
                ["--fresh"],
                ["--model", "other"],
                ["--feedback-rounds", "0"],
                [],
            ):
                if not flags:
                    Image.new("RGB", (100, 80), "red").save(self.path)
                model = Model([page()] * 4)
                with (
                    patch.object(sys, "argv", args + flags),
                    patch.object(detect, "LocalModel", return_value=model),
                ):
                    self.assertEqual(detect.main(), 0)
                self.assertEqual(len(model.prompts), 4)

    def test_batch_resumes_without_loading_model_for_finished_images(self):
        dest = self.root / "results"
        args = [
            "batch_detect.py",
            str(self.root),
            "--output-dir",
            str(dest),
            "--purify",
        ]
        with (
            patch.object(sys, "argv", args),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            with patch.object(batch_detect, "LocalModel", return_value=Model([page()])):
                self.assertEqual(batch_detect.main(), 1)
            with patch.object(
                batch_detect,
                "LocalModel",
                return_value=Model([page()] * 3 + [verdict()]),
            ):
                self.assertEqual(batch_detect.main(), 0)
            with patch.object(batch_detect, "LocalModel", side_effect=AssertionError):
                self.assertEqual(batch_detect.main(), 0)
        self.assertIn(
            "uncertain", (dest / "summary.csv").read_text(encoding="utf-8-sig")
        )

    def test_interrupted_atomic_write_preserves_earlier_result(self):
        dest = self.root / "report.json"
        save_report({"ok": 1}, dest)
        with (
            patch("science_image.checkpoints.os.replace", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            save_report({"ok": 2}, dest)
        self.assertEqual(self.load(dest), {"ok": 1})

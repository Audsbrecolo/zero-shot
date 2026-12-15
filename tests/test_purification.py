"""End-to-end protocol tests with scripted model replies. No weights or network required."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import detect
from science_image.model import HttpModel, OutputLimitError
from science_image.pipeline import observation, run
from science_image.purification.evidence_schema import relevant
from science_image.views import ImageViews
from score_images import score


class Model:
    model = backend = "fixture"
    accepts_token_limit = True

    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []
        self.limits = []

    def ask(self, system, prompt, images, max_tokens):
        self.prompts.append(prompt)
        self.limits.append(max_tokens)
        return json.dumps(next(self.responses))


def item(n, **changes):
    row = dict(
        region="TL", location=f"位置{n}", finding=f"原始描述{n}", direction="ai_generated", alternative="双轴"
    )
    return {**row, **changes}


def page(*entries, more=False):
    return dict(checked="核对", observations=list(entries), has_more=more)


def blind(*ids, visible=True):
    return {"readings": [dict(id=i, visible=visible, reading="独立读数") for i in ids]}


def check(key, **changes):
    row = dict(
        id=key,
        reason="依据",
        status="keep",
        direction="ai_generated",
        visual="agree",
        alternative_status="ruled_out",
        source_ids=[],
        tool="na",
        relations={},
    )
    return {**row, **changes}


def reviews(*rows):
    return {"reviews": list(rows)}


def verdict(*ids):
    return dict(label="ai_generated" if ids else "uncertain", explanation="说明", evidence_ids=list(ids))


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "test.png"
        Image.new("RGB", (100, 80), "white").save(self.path)
        self.views = ImageViews(self.path, profile="paper")

    def test_pagination_and_batches(self):
        ids = [f"E{n}" for n in range(1, 9)]
        model = Model(
            [
                page(*(item(i) for i in range(1, 7)), more=True),
                page(item(6), item(7), item(8)),
                page(),
                page(),
                page(),
                reviews(*(check(k) for k in ids[:6])),
                reviews(check("E8", status="drop"), check("E7")),
                verdict("E2", "E7"),
            ]
        )
        result = run(self.views, model)
        self.assertEqual([e["id"] for e in result["candidates"]], ids)
        self.assertEqual(
            result["evidence_stats"],
            dict(
                by_role=dict(encoding=8, connections=0, notation=0, panels=0),
                candidates=8,
                keep=7,
                drop=1,
                unsure=0,
                duplicates=0,
                cited=2,
            ),
        )
        self.assertNotIn("原始描述8", model.prompts[-1])
        self.assertEqual(model.limits, [2048] * 5 + [4096, 4096, 2048])

    def test_large_single_response_not_truncated(self):
        ids = [f"E{n}" for n in range(1, 9)]
        model = Model(
            [
                page(*(item(n) for n in range(1, 9))),
                page(),
                page(),
                page(),
                reviews(*(check(k) for k in ids[:6])),
                reviews(*(check(k) for k in ids[6:])),
                verdict("E8"),
            ]
        )
        self.assertEqual(run(self.views, model)["verdict"]["evidence_ids"], ["E8"])

    def test_nonprogress_aborts(self):
        with self.assertRaisesRegex(ValueError, "新的观察"):
            run(self.views, Model([page(item(1), more=True)] * 3))

    def test_truncated_api_reply_is_not_accepted(self):
        response = dict(choices=[dict(finish_reason="length", message=dict(content="{}"))])
        with patch("science_image.model.urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
            with self.assertRaises(OutputLimitError):
                HttpModel("fake", "http://localhost/v1").ask("", "", "")

    def test_blind_read_duplicate_and_targeted_feedback(self):
        shared = item(1, box1000=[100, 125, 300, 375])
        model = Model(
            [
                page(shared, item(2)),
                page(shared),
                page(),
                page(),
                blind("E1", "E2"),
                blind("E3"),
                reviews(check("E1"), check("E2", alternative_status="unresolved"), check("E3")),
                blind("E2"),
                reviews(check("E2", alternative_status="explains")),
                verdict("E1"),
            ]
        )
        report = run(self.views, model, purify=True)
        log = report["purification"]
        self.assertEqual(log["boxes_xyxy"]["E1"], [[10, 10, 30, 30]])
        self.assertEqual([event["checked"] for event in log["rounds"]], [["E1", "E2", "E3"], ["E2"]])
        self.assertEqual(log["history"]["E2"][-1]["resolution_reward"], 1)
        for n in (4, 5, 7):
            for secret in ("原始描述", "位置1", "ai_generated", "previous_reward"):
                self.assertNotIn(secret, model.prompts[n])
        self.assertEqual(report["calls"], 10)
        self.assertEqual(report["reviews"][2]["duplicate_of"], "E1")
        self.assertEqual(report["reviews"][2]["reward"], 0.8)
        self.assertEqual(report["evidence_stats"]["drop"], 2)
        self.assertEqual(report["evidence_stats"]["duplicates"], 1)
        self.assertNotIn("原始描述2", model.prompts[-1])
        self.assertNotIn("E3", model.prompts[-1])
        self.assertNotIn("whitespace", self.views.info)

    def test_unresolved_fact_conflict_forces_abstention(self):
        model = Model(
            [
                page(item(1), item(2), item(3)),
                page(),
                page(),
                page(),
                blind("E1", "E2", "E3"),
                reviews(check("E1", relations={"E2": "conflict"}), check("E2"), check("E3")),
                verdict("E3"),
            ]
        )
        report = run(self.views, model, purify=True, feedback_rounds=0)
        self.assertEqual(report["verdict"]["label"], "uncertain")
        self.assertEqual(report["purification"]["unresolved_conflicts"], [["E1", "E2"]])
        self.assertEqual(report["evidence_stats"]["unsure"], 2)
        self.assertEqual(report["evidence_stats"]["keep"], 1)

    def test_conflict_resolved_when_one_reading_explained(self):
        model = Model(
            [
                page(item(1), item(2)),
                page(),
                page(),
                page(),
                blind("E1", "E2"),
                reviews(check("E1", relations={"E2": "conflict"}), check("E2")),
                blind("E1", "E2"),
                reviews(check("E1"), check("E2", alternative_status="explains")),
                verdict("E1"),
            ]
        )
        report = run(self.views, model, purify=True)
        self.assertEqual(report["purification"]["unresolved_conflicts"], [])
        self.assertEqual(report["verdict"], verdict("E1"))

    def test_bounded_feedback_excludes_unsure_from_both_prompts(self):
        cycle = [blind("E1", visible=False), reviews(check("E1", visual="unclear"))]
        model = Model(
            [
                page(item(1)),
                page(),
                page(),
                page(),
                *cycle,
                *cycle,
                *cycle,
                verdict(),
                dict(label="real", explanation="二选一"),
            ]
        )
        report = run(self.views, model, purify=True, binary=True)
        self.assertEqual(len(report["purification"]["history"]["E1"]), 3)
        self.assertEqual(report["purification"]["unresolved_ids"], ["E1"])
        self.assertNotIn("原始描述1", "".join(model.prompts[-2:]))
        self.assertEqual(report["evidence_stats"]["keep"], 0)

    def test_unknown_source_rejected(self):
        fake = reviews(check("E1", tool="supports", source_ids=["invented"]))
        with self.assertRaisesRegex(ValueError, "工具记录"):
            run(
                self.views,
                Model([page(item(1)), page(), page(), page(), blind("E1"), fake, fake]),
                purify=True,
            )

    def test_box_and_reference_checks(self):
        for box in ([0, 0, 0, 20], [False, 0, 1, 2], [0, 0, 1001, 5], ["a"]):
            with self.assertRaisesRegex(ValueError, "box1000"):
                observation(page(item(1, box1000=box)), ["TL"])
        e = item(1, role="encoding", box1000=[0, 0, 500, 500])
        fact = dict(role="encoding", value={"box": [80, 80, 90, 90]}, size=[100, 100])
        self.assertFalse(relevant(e, fact))
        fact["value"]["box"] = [10, 10, 40, 40]
        self.assertTrue(relevant(e, fact))
        self.assertFalse(relevant(e, dict(fact, role="notation")))

    def test_trace_stays_neutral(self):
        for minimum, expected in ((0.01, "keep"), (0.03, "unsure")):
            ae = Mock()
            ae.measure.return_value = dict(
                measured_size=[100, 80], min_error=minimum, models=[dict(error=0.01)]
            )
            model = Model(
                [
                    page(),
                    page(),
                    page(),
                    page(),
                    reviews(check("T_AE")),
                    verdict("T_AE") if expected == "keep" else verdict(),
                ]
            )
            report = run(self.views, model, purify=True, aeroblade=ae)
            self.assertEqual(report["reviews"][0]["direction"], "neutral")
            self.assertEqual(report["reviews"][0]["status"], expected)
            self.assertEqual(report["verdict"]["label"], "uncertain")
            self.assertEqual(report["purification"]["trace_checks"]["T_AE"]["verified"], minimum == 0.01)

    @unittest.skipUnless(find_spec("cv2") and find_spec("skimage"), "optional geometry dependencies")
    def test_real_geometry_remeasured_at_new_scale(self):
        image = Image.new("RGB", (500, 500), "white")
        ImageDraw.Draw(image).rectangle((180, 150, 220, 449), fill="blue")
        image.save(self.path)
        chart = dict(
            chart="bar", x_scale="category", y_scale="linear", plot=[200, 100, 900, 900], tools=["geometry"]
        )
        model = Model(
            [
                chart,
                page(item(1)),
                page(),
                page(),
                page(),
                blind("E1"),
                reviews(check("E1", status="unsure")),
                blind("E1"),
                reviews(check("E1", tool="contradicts", source_ids=["encoding.1.mark.1"], visual="disagree")),
                verdict(),
            ]
        )
        with patch("science_image.encoding.ocr_tool.extract", return_value=[]):
            result = run(ImageViews(self.path, profile="paper"), model, purify=True, encoding_tools=True)
        log = result["purification"]
        self.assertEqual([r["size"] for r in log["measurements"]], [[500, 500], [450, 450]])
        self.assertTrue(log["history"]["E1"][-1]["assessment"]["refuted"])
        self.assertEqual(result["reviews"][0]["status"], "drop")
        json.dumps(result, allow_nan=False)

    def test_cli_shows_dropped_evidence_and_saves_log(self):
        out = self.root / "out.json"
        model = Model(
            [
                page(item(1)),
                page(),
                page(),
                page(),
                blind("E1"),
                reviews(check("E1", alternative_status="explains")),
                verdict(),
            ]
        )
        args = ["detect.py", str(self.path), "--purify", "--show-evidence", "--out", str(out)]
        with patch.object(sys, "argv", args), patch.object(detect, "LocalModel", return_value=model):
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(detect.main(), 0)
        self.assertIn("E1 [剔除]", stdout.getvalue())
        self.assertIn("原始描述1", stdout.getvalue())
        self.assertIn("purification", json.loads(out.read_text(encoding="utf-8")))

    def test_invalid_options_fail_before_loading_model(self):
        for flags in (
            ["--feedback-rounds", "1"],
            ["--purify", "--profile", "microscopy"],
            ["--purify", "--trace-only"],
            ["--show-evidence", "--mode", "direct"],
        ):
            with (
                patch.object(sys, "argv", ["detect.py", str(self.path), *flags]),
                patch.object(detect, "LocalModel") as load,
            ):
                with redirect_stderr(io.StringIO()):
                    self.assertNotEqual(detect.main(), 0)
                load.assert_not_called()

    def test_scoring_rejects_mixed_feedback_settings(self):
        rows = ["image,label,report,source"]
        for n in range(2):
            path = self.root / f"{n}.png"
            Image.new("RGB", (100, 80 + n), "white").save(path)
            report = run(
                ImageViews(path, profile="paper"),
                Model([page()] * 4 + [verdict()]),
                purify=True,
                feedback_rounds=n,
            )
            detect.save_report(report, self.root / f"{n}.json")
            rows.append(f"{n}.png,real,{n}.json,test")
        manifest = self.root / "set.csv"
        manifest.write_text("\n".join(rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "分开统计"):
            score(manifest)

    def test_cross_batch_duplicate(self):
        ids = [f"E{n}" for n in range(1, 7)]
        model = Model(
            [
                page(*(item(n) for n in range(1, 7))),
                page(item(1)),
                page(),
                page(),
                blind(*ids),
                blind("E7"),
                reviews(*(check(k) for k in ids)),
                reviews(check("E7")),
                verdict("E1"),
            ]
        )
        report = run(self.views, model, purify=True)
        self.assertEqual(report["reviews"][6]["duplicate_of"], "E1")
        self.assertNotIn("E7", model.prompts[-1])

    def test_measurement_budget_covers_each_observation(self):
        from science_image.purification.verification_tool import lookup

        def fact(box):
            return dict(size=[100, 100], role="encoding", value={"box": box})

        facts = {f"A{i}": fact([5, 5, 10, 10]) for i in range(20)}
        facts.update(right=fact([80, 80, 90, 90]), left=fact([0, 0, 40, 40]))
        left = dict(role="encoding", boxes_xyxy=[[0, 0, 80, 80]], original_size=[200, 200])
        right = dict(role="encoding", box1000=[800, 800, 900, 900])
        selected = lookup({("encoding", 0): dict(facts=facts)}, "encoding", 0, [left, right], limit=2)
        self.assertEqual(list(selected), ["left", "right"])
        self.assertFalse(relevant(left, facts["right"]))

    @unittest.skipUnless(find_spec("torch"), "optional local model dependency")
    def test_local_truncation_vs_eos(self):
        import torch

        from science_image.model import LocalModel

        local = LocalModel.__new__(LocalModel)
        local.torch = torch
        local.processor = Mock()
        local.processor.return_value.to.return_value = {"input_ids": torch.tensor([[1]])}
        local.processor.batch_decode.return_value = ["{}"]
        local.network = Mock()
        local.network.generation_config.eos_token_id = [9, 10]
        local.network.generate.return_value = torch.tensor([[1, 2, 3]])
        with self.assertRaises(OutputLimitError):
            local._generate("", "", [], max_tokens=2)
        local.network.generate.return_value = torch.tensor([[1, 2, 9]])
        self.assertEqual(local._generate("", "", [], max_tokens=2), "{}")

"""Active feedback on synthetic figures and scripted reviews. No labels or model downloads."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image, ImageDraw
import numpy as np
from test_decision import Model, blind
from compare_purification import compare
from test_render_four import checked, shapes
from test_render_instruments import controlled_render, empty_probe
from test_render_judge import preamble, answer
from science_image.checkpoints import Checkpoints
from science_image.decision import DecisionOptions
from science_image.evidence_log import records
from science_image.pipeline import run
from science_image.purification import active_tools as tools
from science_image.views import ImageViews


class ActiveTools(unittest.TestCase):
    def test_paired_report_guards_and_abstentions(self):
        old = dict(
            status="ok",
            truth="real",
            label="ai_generated",
            binary_label="ai_generated",
            image_sha256="sha",
            render_judge="adaptive",
        )
        new = dict(old, label="uncertain", binary_label="real")
        pair = compare({"a": old}, {"a": new})[0]
        self.assertEqual(pair["label_change"], "错误转弃判")
        self.assertEqual(pair["binary_label_change"], "纠正")
        with self.assertRaises(ValueError):
            compare({"a": old}, {"a": dict(new, image_sha256="different")})
        self.assertEqual(compare({"a": old}, {"a": dict(new, status="error")})[0]["label_change"], "缺结果")

    def test_ocr_rechecks_local_position_without_creating_source_vote(self):
        item = dict(id="E7", role="notation", finding="比较 'Label'", boxes_xyxy=[[10, 20, 50, 40]])
        image = Image.new("RGB", (100, 60), "white")
        req = tools.plan(item, ["location"], 1)
        with patch.object(
            tools.ocr_tool,
            "extract",
            return_value=[
                dict(text="Label", confidence=0.96, box=[8, 8, 68, 38]),
                dict(text="Guess", confidence=0.41, box=[8, 8, 65, 40]),
            ],
        ):
            proof = tools.acquire(image, item, req, {})
        self.assertEqual(proof["tokens"], [dict(text="Label", confidence=0.96, box=[10, 20, 30, 30])])
        self.assertEqual(proof["status"], "located")
        old = {"Label": dict(status="outside_only", hits=[])}
        self.assertEqual(tools.positions_with_hits(old, [proof])["Label"]["status"], "overlap")
        self.assertEqual(old["Label"]["status"], "outside_only")
        with patch.object(tools.ocr_tool, "extract", side_effect=FileNotFoundError):
            missing = tools.acquire(image, item, tools.plan(item, ["reading"], 2), {})
        self.assertEqual(missing["status"], "unavailable")
        self.assertEqual(tools.positions_with_hits(old, [missing]), old)
        self.assertNotEqual(missing["variant"], req["variant"])

    def test_ink_and_regrouping_are_local_checks(self):
        im = Image.new("RGB", (140, 100), "white")
        source = {"empty_box": [5, 5, 25, 25]}
        ImageDraw.Draw(im).line([10, 10, 22, 10], fill=(201, 201, 201))
        self.assertEqual(tools.geometry(im, "empty_tip", 195, source)["status"], "confirmed")
        self.assertEqual(tools.geometry(im, "empty_tip", 215, source)["status"], "unstable")
        box = [10, 5, 100, 90]
        with patch.object(tools.probes, "_bars", return_value=dict(box=box, counts=[2, 3], legend=[1, 2])):
            self.assertEqual(
                tools.bar_test(im, 14, dict(counts=[2, 3], legend=2), box)["status"], "confirmed"
            )
            self.assertEqual(
                tools.bar_test(im, 18, dict(counts=[3, 3], legend=2), box)["status"], "unstable"
            )
            self.assertEqual(
                tools.bar_test(im, 18, dict(counts=[2, 3], legend=2), [105, 5, 120, 80])["status"],
                "inconclusive",
            )

    def test_controls_are_recomputed_and_empty_image_is_unknown(self):
        for kind, metric in [("repeat", "repeat_score_x1000"), ("edge", "edge_std")]:
            check = {"score": 0.6, "metric": metric}
            result = tools.render_test(Image.new("RGB", (60, 60), "white"), kind, 144, check)
            self.assertEqual(result["status"], "inconclusive")
            self.assertIsNone(result["score"])
            self.assertEqual(set(result["readings"]), {"native", "white248", "resize75", "resize73_jpeg80"})
            self.assertNotIn("score", tools.visible(result))
        data = np.random.default_rng(0).integers(0, 255, (96, 96), dtype=np.uint8)
        r = tools.trace_test(Image.fromarray(data), [16, 16, 80, 80], "horizontal")
        self.assertEqual(r["status"], "measured")
        self.assertNotIn("score", r)
        json.dumps(r, allow_nan=False)


class Feedback(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        p = self.root / "not-a-model-input.png"
        shapes().save(p)
        self.v = ImageViews(p, profile="paper")
        for target, value in (
            ("science_image.encoding.ocr_tool.extract", []),
            ("science_image.probes.preflight", empty_probe()),
            ("science_image.rendering.measure", controlled_render()),
            (
                "science_image.decision.render_judge.retest",
                dict(
                    repeat=dict(score=0.21, spatial=[dict(score=0.1), dict(score=0.3)]),
                    edge=dict(score=0.15),
                ),
            ),
        ):
            ctx = patch(target, return_value=value)
            ctx.start()
            self.addCleanup(ctx.stop)

    def ck(self, mode):
        return Checkpoints(self.root, self.v.info["sha256"], dict(purification_mode=mode))

    def pipeline(self, model, rounds=2, mode="active"):
        return run(
            self.v,
            model,
            checkpoint=self.ck(mode),
            policy="render_four",
            binary=True,
            feedback_rounds=rounds,
            decision_options=DecisionOptions(purification_mode=mode),
        )

    def test_resume_after_tools_and_show_only_after_blind(self):
        with patch.object(
            tools,
            "render_test",
            return_value=dict(status="confirmed", score=0.042, readings={"native": 123}),
        ) as measure:
            with self.assertRaisesRegex(AssertionError, "Unexpected call"):
                self.pipeline(Model(preamble()[:-1]))
            self.assertTrue((self.ck("active").path / "purification_tools_1.json").is_file())
            m = Model(
                [blind("E1"), dict(reviews=[checked("E1", "repeat")]), preamble()[-1], answer(), answer()]
            )
            report = self.pipeline(m)
            self.assertEqual(measure.call_count, 1)
        self.assertNotIn('"native":123', m.log[0][0])
        self.assertIn('"native":123', m.log[1][0])
        self.assertNotIn("0.042", m.log[1][0])
        self.assertIn('"native":123', m.log[-1][0])
        self.assertEqual(report["decision"]["adaptive"]["fusion"]["score"], 0.042)
        self.assertEqual(report["decision"]["outcome"], "accepted")
        self.assertEqual(sum(e["record_type"] == "purification_tool" for e in records(report)), 1)
        self.assertEqual(self.pipeline(Model([]))["purification"], report["purification"])

    def test_active_read_recovery_and_separate_diagnostics(self):
        read = dict(id="E1", visible=True, reading="两格均为方框", comparability="valid")
        m = Model(preamble()[:-1] + [
            dict(readings=[read, read.copy()]), dict(reviews=[checked("E1", "repeat")]),
            preamble()[-1], answer(), answer(),
        ])
        with patch.object(tools, "render_test", return_value=dict(status="confirmed", score=0.042)):
            report = self.pipeline(m)
        event = report["purification"]["history"]["E1"][-1]
        self.assertEqual(event["reading"]["duplicates_removed"], 1)
        self.assertEqual(report["purification"]["rounds"][-1]["stability_rewards"]["E1"], 1.0)
        for record in (report["reviews"][0], report["decision"]["adaptive"]["items"]["E1"]):
            self.assertEqual(record["visual_status"], "visible")
            self.assertEqual(record["comparability_reward"], 1.0)
            self.assertEqual(record["measurement_status"], "confirmed")
        self.assertEqual(report["decision"]["adaptive"]["fusion"]["score"], 0.042)

    def test_sign_change_vetoes_the_primary_and_the_forced_screen(self):
        alt = answer(
            label="uncertain", evidence_ids=[], comparability="unclear", alternative_strength="unclear"
        )
        replies = preamble()[:-1] + [
            blind("E1"),
            dict(reviews=[dict(checked("E1", "repeat"), alternative_status="ruled_out")]),
            preamble()[-1],
            alt,
        ]
        with patch.object(
            tools, "render_test", return_value=dict(status="unstable", score=-0.77)
        ) as measure:
            report = self.pipeline(Model(replies))
            self.assertEqual(measure.call_count, 1)
        self.assertEqual(report["verdict"]["label"], "uncertain")
        self.assertEqual(report["decision"]["adaptive"]["items"]["E1"]["why"], "supplement_unstable")
        self.assertEqual(report["binary_comparison"]["evidence_ids"], ["E2"])
        self.assertFalse(report["reviews"][0]["instrument_vote"])
        self.assertEqual(report["purification"]["rounds"][-1]["stopped"]["E1"], "tool_unstable")

    def test_second_variant_and_ablation(self):
        follow = [blind("E1"), dict(reviews=[checked("E1", "repeat", "unsure")])]
        m = Model(
            preamble()[:-1]
            + follow
            + [blind("E1"), dict(reviews=[checked("E1", "repeat")]), preamble()[-1], answer(), answer()]
        )
        with patch.object(
            tools, "render_test", return_value=dict(status="confirmed", score=0.25)
        ) as measure:
            report = self.pipeline(m)
            self.assertEqual([c.args[2] for c in measure.call_args_list], [144, 176])
        self.assertEqual(report["purification"]["rounds"][2]["resolved_from_unsure"], {"E1": 1})
        self.assertEqual(len(report["reviews"][0]["supplements"]), 2)
        with patch.object(tools, "collect", side_effect=AssertionError):
            m = Model(
                preamble()[:-1]
                + [blind("E1"), dict(reviews=[checked("E1", "repeat")]), preamble()[-1], answer(), answer()]
            )
            old = self.pipeline(m, 1, "standard")
        self.assertNotIn("supplements", old["reviews"][0])
        self.assertEqual(old["decision"]["adaptive"]["fusion"]["score"], 0.1)


if __name__ == "__main__":
    unittest.main()

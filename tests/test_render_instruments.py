"""No downloaded weights or labeled examples. Exercise the actual pipeline and checkpoints."""

from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_decision import SMALL, Model, blind, row
from test_render_four import checked, plan, shapes

from science_image import instruments, rendering, views
from science_image.checkpoints import Checkpoints
from science_image.evidence_log import records
from science_image.model import OutputLimitError
from science_image.pipeline import run
from science_image.recovery import InvalidReply, split_or_mark, missing_reading


def controlled_render():
    d = rendering.measure(shapes())
    for r in [d, *d["controls"].values()]:
        r.update(repeat_score_x1000=1.0, q10=0.001, edge_std=1.0)
    return d


def empty_probe():
    return dict(
        probes=dict(size=[330, 140], nodes=[], free_tips=[], bars=None),
        text_edges=dict(status="ocr_unavailable", edges=[], threshold_px=5.0),
        notation=dict(regions=[]),
        leads=[],
    )


def mismatch():
    sample = empty_probe()
    sample["probes"]["bars"] = dict(
        status="review",
        box=[25, 15, 260, 95],
        counts=[3, 4],
        legend=[[2, 3, 11, 10], [15, 3, 22, 10]],
        repeats=5,
        trials=5,
    )
    return sample


def count_review(key):
    return dict(
        row(key, direction="neutral"),
        tool="supports",
        source_ids=["encoding.0.probe.1"],
        basis="ordinary",
        alternative_status="na",
    )


def verified_pair():
    return plan() + [
        blind("E1"),
        blind("E2", "E3"),
        {"reviews": [count_review("E1"), checked("E2", "repeat"), checked("E3", "edge")]},
    ]


def qualify(result):
    return dict(
        checks=[
            dict(id=i, result=result, evidence="逐组核查分割位置和同图参照") for i in ("E1", "E2", "E3")
        ]
    )


class InstrumentsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        p = self.root / "input.png"
        shapes().save(p)
        self.v = views.ImageViews(p, profile="paper")
        for path, value in (
            ("science_image.encoding.ocr_tool.extract", []),
            ("science_image.probes.preflight", mismatch()),
            ("science_image.rendering.measure", controlled_render()),
        ):
            ctx = patch(path, return_value=value)
            ctx.start()
            self.addCleanup(ctx.stop)

    def ck(self):
        return Checkpoints(self.root, self.v.info["sha256"], dict(policy="render_four"))

    def pipeline(self, model, rounds=0):
        return run(
            self.v,
            model,
            checkpoint=self.ck(),
            policy="render_four",
            decision_options=replace(SMALL, render_judge="strict"),
            feedback_rounds=rounds,
            binary=True,
        )

    def test_two_mechanisms_enter_actual_primary_judge(self):
        response = dict(
            label="ai_generated",
            evidence_ids=["E1", "E2"],
            counter_ids=[],
            explanation="计数矛盾和渲染对照",
            alternative_analysis="排查遮挡、重采样",
        )
        m = Model(verified_pair() + [qualify("ruled_out"), response])
        report = self.pipeline(m)
        self.assertEqual(report["decision"]["outcome"], "accepted")
        self.assertEqual(report["verdict"]["evidence_ids"], ["E1", "E2"])
        self.assertEqual(len(report["decision"]["fusion"]["groups"]), 2)
        self.assertEqual(report["binary_comparison"]["basis"], "primary")
        self.assertIn("all_counts_equal_legend", m.log[-1][0])
        self.assertIn("repeat_score_x1000", m.log[-1][0])
        self.assertFalse(m.replies)
        rows = list(records(report))
        self.assertEqual(sum(x["record_type"] == "agent" for x in rows), 4)
        self.assertEqual(sum(x["record_type"] == "purification_round" for x in rows), 1)
        self.assertEqual(self.ck().completed()["verdict"], report["verdict"])

    def test_normal_explanation_stops_primary(self):
        report = self.pipeline(
            Model(verified_pair() + [qualify("explains"), dict(label="real", explanation="weak")])
        )
        self.assertIsNone(report["decision"]["instruments"]["score"])
        self.assertEqual(report["verdict"]["label"], "uncertain")
        self.assertFalse(any(report["decision"]["fusion"]["support"].values()))

    def test_contradictory_reading_is_not_a_vote(self):
        seq = verified_pair()
        seq[-1]["reviews"][0]["reason"] = "各组柱数与图例项数一致"
        report = self.pipeline(Model(seq))
        self.assertEqual(report["verdict"]["label"], "uncertain")
        self.assertNotIn("E1", report["decision"]["eligible_ids"])
        entry = report["purification"]["history"]["E1"][0]
        self.assertIn("一致", entry["raw_review"]["reason"])
        self.assertTrue(entry["review"]["numeric_conflict"])
        self.assertEqual(entry["after_graph"]["reward"], 0)
        self.assertEqual(entry["after_graph"]["fact_reward"], 0)
        self.assertEqual(report["binary_comparison"]["basis"], "instrument_screen")
        self.assertEqual(report["candidates"][0]["numeric"]["differences"], [1, 2])

    def test_correlated_measurements_are_a_single_weak_vote(self):
        seq = plan() + [
            blind("E1", "E2"),
            dict(
                reviews=[
                    dict(checked("E1", "repeat"), alternative_status="ruled_out"),
                    dict(checked("E2", "edge"), alternative_status="ruled_out"),
                ]
            ),
        ]
        with patch("science_image.probes.preflight", return_value=empty_probe()):
            r = self.pipeline(Model(seq))
        self.assertEqual(r["decision"]["outcome"], "weak_support")
        self.assertEqual(len(r["decision"]["fusion"]["groups"]), 1)
        self.assertTrue(r["decision"]["fusion"]["support"]["ai_generated"] > 0.0)
        self.assertEqual(r["verdict"]["label"], "uncertain")
        self.assertEqual(r["binary_comparison"]["label"], "ai_generated")
        event = json.loads((self.ck().path / "purification_round_0.json").read_text())
        for field in ("fact_rewards", "source_rewards", "anomaly_rewards", "instrument_scores"):
            self.assertEqual(event[field], r["purification"]["rounds"][0][field])
            self.assertTrue(event[field]["E1"] > 0)
        self.assertEqual(set(r["binary_comparison"]["evidence_ids"]), {"E1", "E2"})

    def test_bad_plans_invalid_review_and_limits_keep_measurements(self):
        class Broken:
            backend = model = "scripted"
            accepts_token_limit = True

            def ask(self, system, prompt, images, max_tokens):
                if "按任务列表" in prompt:
                    return '{"readings":[]}'
                if "checked" in prompt:
                    raise OutputLimitError('{"partial"')
                return "{}"

        report = self.pipeline(Broken())
        self.assertTrue(report["format_degraded"])
        self.assertEqual(report["verdict"]["label"], "uncertain")
        self.assertEqual(len(report["candidates"]), 3)
        self.assertTrue(all(r["status"] == "unsure" for r in report["reviews"]))
        root = self.ck().path
        self.assertEqual(len(list(root.glob("agent_*.json"))), 4)
        self.assertTrue((root / "purification_round_0.json").is_file())
        rejected = [json.loads(f.read_text()) for f in (root / "rejected").glob("*.json")]
        self.assertTrue(any(r["raw"] == '{"partial"' for r in rejected))

    def test_no_text_overlay(self):
        with patch("PIL.ImageDraw.ImageDraw.text", side_effect=AssertionError):
            self.v.info["rendering"] = {}
            im = self.v.sheet([("encoding", "Z1"), ("encoding", "Z2")])
        self.assertEqual(im.info["crop_order"], ["encoding Z1 1", "encoding Z2 1"])
        self.assertTrue(instruments.CAPTION.search("connections Z3 1"))

    def test_different_grays_and_uncertain_comparisons(self):
        raw = dict(reason="灰度值完全一致（48/132）")
        e = dict(numeric=dict(all_pixels_equal=False), finding="48/132")
        self.assertTrue(instruments.reconcile(e, raw)["numeric_conflict"])
        d = controlled_render()
        d["controls"]["resize75"]["edge_std"] = None
        self.assertIsNone(instruments.contrast(d, d["controls"], "edge_std")[0])
        d["controls"]["resize75"]["edge_std"] = 4.0
        self.assertEqual(instruments.contrast(d, d["controls"], "edge_std")[0], 0.0)
        d["controls"]["resize73_jpeg80"]["edge_std"] = 4.0
        self.assertLess(instruments.contrast(d, d["controls"], "edge_std")[0], 0.0)
        self.assertIsNone(instruments.binary_choice(dict(score=0.0), False))
        self.assertIsNone(instruments.binary_choice(dict(score=1.0), True))

    def test_split_keeps_valid_sibling_and_does_not_swallow_runtime_errors(self):
        def flaky(subset):
            if len(subset) > 1 or subset[0]["id"] == "E2":
                raise InvalidReply()
            return {"E1": {"visible": True}}

        items = [dict(id="E1"), dict(id="E2")]
        out = split_or_mark(items, flaky, missing_reading)
        self.assertTrue(out["E1"]["visible"])
        self.assertTrue(out["E2"]["unavailable"])
        with self.assertRaises(RuntimeError):
            split_or_mark(items, lambda x: self.crash(), missing_reading)

    @staticmethod
    def crash():
        raise RuntimeError("CUDA unavailable")

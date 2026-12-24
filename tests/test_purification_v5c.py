"""Graded factual retention and its boundary with source adjudication."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from science_image import instruments
from science_image.decision import DecisionOptions, applicability_tool, evidence_fusion, render_judge
from science_image.decision.recheck import measurement_panel
from science_image.pipeline import review
from science_image.purification import active_tools, grounding, purify, reliability_tool


class GradedReview(unittest.TestCase):
    def setUp(self):
        self.item = dict(id="E1", role="notation", region="TEXT1", box1000=[0, 0, 500, 500],
                         original_size=[100, 100], boxes_xyxy=[[0, 0, 50, 50]], location="左上",
                         finding="两处文字基线一致", alternative="使用了相同的字体", direction="neutral")
        self.raw = dict(id="E1", status="keep", visual="agree", tool="na", source_ids=[],
                        alternative_status="na", direction="real", basis="ordinary",
                        reason="均能辨认", relations={})
        self.reading = dict(visible=True, reading="两处文字基线一致")
        self.history = [dict(reading=self.reading, review=self.raw)]

    def evaluate(self, **changes):
        return grounding.evaluate(self.item, self.reading, dict(self.raw, **changes),
                                  self.history, {}, {}, graded=True)[1]

    def test_score_boundaries_and_zero(self):
        for score, tier in [(0.75, "strong"), (0.7499, "weak"), (0.5, "weak"),
                            (0.4999, "context"), (0.3, "context"), (0.2999, "unsure")]:
            self.assertEqual(reliability_tool.fact_tier(score), tier)
        self.assertEqual(reliability_tool.available_mean([1, 0, None]), 0.5)

    def test_active_visual_followup_and_fusion(self):
        image = Image.new("RGB", (100, 100))
        views = SimpleNamespace(image=image, overview=image, info={"rendering": {}, "panels": {}})
        resolver = SimpleNamespace(options=DecisionOptions(), cases=[])
        def ask(stage, prompt, images, validate, **kwargs):
            if "独立复查" in stage:
                return validate(dict(readings=[dict(self.reading, id="E1")]))
            self.assertIn("status 只判断观察事实", prompt)
            return validate(dict(reviews=[self.raw]))
        with patch("science_image.render_four.render_facts", return_value=[]), patch.object(
                active_tools, "text_test", return_value=dict(status="inconclusive")):
            rows, log = purify(views, [self.item], ask, review, 2, resolver=resolver, grounded=True)
        first, second = log["history"]["E1"]
        self.assertIn("repeat_read", first["after_graph"]["issues"])
        self.assertEqual(first["after_graph"]["status"], "unsure")
        self.assertEqual(log["rounds"][-1]["fact_tiers"], {"E1": "strong"})
        self.assertIsNone(second["assessment"]["components"]["tool"])
        row, = rows
        self.assertEqual((row["status"], row["direction"], row["source_reward"]), ("keep", "neutral", 0))
        self.assertEqual((row["fact_reward"], row["reliability"]), (1, 1))
        cards = applicability_tool.assess(views, [self.item], {"E1": row}, log, self.fail, resolver.options)
        fused = evidence_fusion.fuse(cards, log, resolver.options)
        self.assertIsNone(fused["E1"]["vote"])
        self.assertEqual(fused["E1"]["weight"], 0)
        self.assertEqual(self.raw["direction"], "real")
        _, control = grounding.evaluate(self.item, self.reading, self.raw, self.history, {}, {})
        self.assertEqual((control["reliability"], control["status"]), (0.5, "unsure"))

    def test_normal_explanation_and_uncertainty_do_not_create_votes(self):
        for alt in ("explains", "unresolved"):
            decision = self.evaluate(alternative_status=alt, basis="provenance")
            self.assertEqual((decision["status"], decision["direction"], decision["reward"]),
                             ("keep", "neutral", 0))
        self.assertEqual(self.evaluate(alternative_status="explains")["fact_tier"], "weak")
        self.item["boxes_xyxy"] = [[0, 0, 100, 100]]
        self.assertEqual(self.evaluate(alternative_status="explains")["fact_tier"], "context")
        self.assertEqual(self.evaluate(status="unsure")["fact_tier"], "unsure")
        self.assertEqual(self.evaluate(visual="unclear")["fact_tier"], "unsure")

    def test_refutation_invalid_support_and_graph_override(self):
        key = "notation.0.glyph.1"
        f = dict(role="notation", reliable=True, size=[100, 100], value=dict(box=[0, 0, 20, 20]))
        raw = dict(self.raw, tool="contradicts", source_ids=[key], visual="disagree")
        _, d = grounding.evaluate(self.item, self.reading, raw, [], {key: f}, {}, graded=True)
        self.assertEqual((d["fact_tier"], d["reliability"]), ("drop", 0))
        raw.update(tool="supports", visual="agree")
        f["reliable"] = False
        _, d = grounding.evaluate(self.item, self.reading, raw, [], {key: f}, {}, graded=True)
        self.assertEqual(d["status"], "unsure")
        self.assertIn("tool", d["issues"])
        d = self.evaluate(basis="provenance", alternative_status="ruled_out")
        self.assertGreater(d["reward"], 0)
        d.update(status="unsure", instrument_vote=True)
        grounding.finalize({"E1": d})
        self.assertEqual((d["fact_tier"], d["direction"], d["reward"], d["instrument_vote"]),
                         ("unsure", "neutral", 0, False))

    def test_context_cannot_reenter_through_replicated_measurement(self):
        check = dict(kind="repeat", score=0.7)
        item = dict(self.item, origin_fact="notation.0.render.repeat", numeric=check)
        log = dict(history={"E1": [dict(review=self.raw, after_graph={})]}, relations=[])
        tests = dict(repeat=dict(score=0.5, spatial=[dict(score=0.3)] * 2))
        for tier, alt in [("context", "na"), ("weak", "explains")]:
            row = dict(status="keep", fact_tier=tier, alternative_status=alt, issues=[],
                       reason="局部观察", fact_reward=0.5, source_reward=0)
            reviews = {"E1": row}
            raw = instruments.panel([item], reviews, log)
            panel = measurement_panel(raw["records"], reviews, log)
            self.assertIsNone(panel["score"])
            items = render_judge.build_items([item], reviews, {}, panel, tests)
            self.assertFalse(items["E1"]["eligible"])
            self.assertEqual(items["E1"]["weight"], 0)

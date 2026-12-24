"""Regression tests for the active render_four evidence path."""
import unittest
from types import SimpleNamespace

from PIL import Image

from science_image.purification import active_tools as tools
from science_image.purification.evidence_schema import readings
from science_image.purification.verification_tool import blind_read


class BlindReadings(unittest.TestCase):
    def test_exact_duplicates_only_and_only_when_enabled(self):
        row = dict(id="E2", visible=True, reading="0")
        data = dict(readings=[row, row.copy()])
        with self.assertRaises(ValueError):
            readings(data, ["E2"])
        self.assertEqual(readings(data, ["E2"], deduplicate=True),
                         {"E2": dict(visible=True, reading="0", duplicates_removed=1)})
        for change in (dict(visible=False), dict(visible=1), dict(id="E9"), dict(reading="O"),
                       dict(reading=""), dict(reading="0 ")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                readings(dict(readings=[row, dict(row, **change)]), ["E2"], deduplicate=True)
        with self.assertRaises(ValueError):
            readings(data, ["E2", "E3"], deduplicate=True)

    def test_shared_cells_and_one_response_per_id(self):
        a, b = [0, 0, 12, 10], [15, 10, 28, 25]
        items = [dict(id="E2", comparison_boxes=[a, b]), dict(id="E3", comparison_boxes=[b])]
        views = SimpleNamespace(info={"probes": {}, "rendering": {}}, image=Image.new("RGB", (40, 40)))
        def ask(stage, prompt, images, validate, **kwargs):
            self.assertIn('{"E2":[1,2],"E3":[2]}', prompt)
            self.assertEqual(images[0].info["crop_order"], ["E2", "E2,E3"])
            return validate(dict(readings=[dict(id=k, visible=True, reading="0") for k in ("E2","E2","E3")]))
        result = blind_read(views, items, "notation", ask, "test", 0, {}, isolated=True, active=True)
        self.assertEqual(result["E2"]["duplicates_removed"], 1)
        self.assertNotIn("duplicates_removed", result["E3"])


class Remeasurement(unittest.TestCase):
    def test_neutral_can_be_rechecked_but_never_certifies_stability(self):
        self.assertEqual(tools.render_status(0, 0.2), "measured")
        self.assertEqual(tools.render_status(-0.2, None), "inconclusive")
        self.assertEqual(tools.render_status(-0.2, -0.1), "confirmed")
        neutral = dict(tool="repeat", ref="a", status=tools.render_status(-0.2, 0), score=0)
        self.assertEqual(neutral["status"], "neutral")
        d = dict(issues=[], status="keep", instrument_score=-0.2, instrument_vote=True, reward=1)
        tools.apply([neutral], d, {})
        self.assertEqual(d["supplement_change"], "neutral")
        self.assertIsNone(tools.stop_after_first(neutral, d, []))
        self.assertFalse(d["instrument_vote"])
        self.assertTrue(d["supplement_unstable"])
        flip = dict(tool="repeat", ref="b", status=tools.render_status(-0.2, 0.1), score=0.1)
        tools.apply([neutral, flip], d, {})
        self.assertEqual(d["supplement_change"], "reversed")
        self.assertEqual(tools.stop_after_first(flip, d, []), "tool_unstable")

    def test_selective_second_round(self):
        entry = dict(reading={"visible": True, "reading": "X"},
                     review=dict(visual="agree", tool="supports", alternative_status="na", direction="neutral"),
                     after_graph=dict(issues=["reliability"]), assessment={})
        history = [entry, entry]
        d = dict(issues=["reliability"])
        proof = dict(status="located")
        self.assertEqual(tools.stop_after_first(proof, d, history), "anchor_located")
        self.assertEqual(tools.stop_after_first(dict(status="confirmed"), d, history), "no_new_information")
        changed = [entry, dict(entry, reading={"visible": True, "reading": "Y"})]
        for issue in ("reading", "location", "alternative", "conflict"):
            self.assertIsNone(tools.stop_after_first(proof, dict(issues=[issue]), changed))
        missing = [entry, dict(entry, reading={"visible": False, "unavailable": True})]
        self.assertIsNone(tools.stop_after_first(proof, d, missing))
        self.assertIsNone(tools.stop_after_first(proof, dict(d, instrument_score=0.5), history))
        self.assertIsNone(tools.stop_after_first(dict(status="unstable"), dict(issues=["conflict"]), history))

    def test_issue_controls_tool_without_skipping_directional_retest(self):
        item = dict(id="E1", role="notation", numeric=dict(kind="repeat"), boxes_xyxy=[[0, 0, 8, 9]])
        self.assertEqual(tools.plan(item, ["location"], 1)["tool"], "ocr")
        item["numeric"]["score"] = 0.1
        self.assertEqual(tools.plan(item, ["location"], 1)["tool"], "repeat")
        self.assertIn("正常解释", tools.plan(item, ["alternative"], 2)["question"])

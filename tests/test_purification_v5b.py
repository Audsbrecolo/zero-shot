"""Regression tests for the active render_four evidence path."""
import unittest
from types import SimpleNamespace

from PIL import Image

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

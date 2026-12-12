"""Agent 3 tests are offline. Optional packages are only needed for enabled cases."""

import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from science_image.model import HttpModel
from science_image.pipeline import observation, run
from science_image.views import ImageViews

AVAILABLE = all(importlib.util.find_spec(k) for k in ("cv2", "skimage", "rapidfuzz", "pint"))
if AVAILABLE:
    from science_image import notation as notes
    from science_image.encoding import ocr_tool

BOX = [0, 0, 1000, 1000]
PAIR = dict(kind="term", boxes=[[0, 0, 500, 1000], [500, 0, 1000, 1000]], tools=["glyph", "consistency"])


def token(text, box=(2, 3, 22, 18)):
    return ocr_tool.token(text, box, 0.98, preserve_raw=True)


def readings(*texts):
    return [dict(text=text, id=f"TEXT{i}", status="agree") for i, text in enumerate(texts, 1)]


class RoutingTests(unittest.TestCase):
    @unittest.skipUnless(AVAILABLE, "install requirements-notation.txt")
    def test_raw_is_opt_in(self):
        base = ocr_tool.token("−3", [0, 0, 1, 1], 0.9)
        self.assertNotIn("raw", base)
        self.assertEqual(base["text"], "-3")
        self.assertEqual(token("−3")["raw"], "−3")
        self.assertEqual(token("–3")["raw"], "–3")

    def test_reject_shared_alias_and_incompatible_modes(self):
        for alias in ("base", "a1", "a2"):
            with self.assertRaises(ValueError):
                HttpModel(
                    "base", "http://localhost", encoding_lora="a1", connections_lora="a2", notation_lora=alias
                )
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "x.png"
            Image.new("RGB", (100, 100)).save(f)
            for profile, mode in (("paper", "direct"), ("microscopy", "agents")):
                with self.assertRaises(ValueError):
                    run(ImageViews(f, profile=profile), object(), notation_tools=True, mode=mode)


@unittest.skipUnless(AVAILABLE, "install requirements-notation.txt")
class NotationTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (100, 40), "white")
        draw = ImageDraw.Draw(self.image)
        for left in (7, 57):
            draw.rectangle((left, 7, left + 12, 27), outline="black", width=3)

    def test_plan_validation_and_no_text(self):
        for invalid in (
            dict(kind="a"),
            dict(tools=["shell"]),
            dict(boxes=[]),
            dict(boxes=[BOX] * 5),
            dict(boxes=[BOX, BOX]),
            dict(boxes=[[0, 0, 1, False]]),
            dict(boxes=[[0, 0, 0, 2]]),
            dict(boxes=[[0, 3, float("nan"), 4]]),
            dict(boxes=[[0, 0, 1001, 2]]),
        ):
            with self.assertRaises(ValueError):
                notes.plan(dict(PAIR, **invalid))
        with patch.object(ocr_tool, "extract") as extract:
            result = notes.measure(self.image, dict(kind="other", tools=[], boxes=[]))
            self.assertFalse(result["tools"])
            extract.assert_not_called()

    def test_visual_alignment_and_coordinates(self):
        with patch.object(ocr_tool, "extract", return_value=[token("O")]) as extract:
            result = notes.measure(self.image, PAIR)
        self.assertEqual(extract.call_count, 4)
        self.assertTrue(extract.call_args.kwargs["preserve_raw"])
        self.assertEqual(result["tools"], ["text_region", "glyph", "consistency"])
        second = result["regions"][1]
        self.assertEqual(second["box"], [50, 0, 100, 40])
        self.assertEqual(second["readings"][1]["tokens"][0]["box"], [51, 2, 61, 9])
        self.assertEqual(second["segments"][0]["box"], [57, 7, 70, 28])
        self.assertEqual(second["segments"][0]["holes"], 1)
        pair = result["glyph"]["comparisons"][0]
        self.assertEqual(pair["ssim"], 1)
        self.assertFalse(pair["contour_changed"])
        self.assertEqual(result["consistency"][0]["kind"], "same")
        json.dumps(result, allow_nan=False)
        ImageDraw.Draw(self.image).rectangle((57, 14, 61, 18), fill="white")
        with patch.object(ocr_tool, "extract", return_value=[token("O")]):
            altered = notes.measure(self.image, PAIR)["glyph"]["comparisons"][0]
        self.assertLess(altered["ssim"], 1)
        self.assertTrue(altered["contour_changed"])

    def test_ambiguous_reading_and_merged_runs_block_alignment(self):
        with patch.object(ocr_tool, "extract", side_effect=[[token(t)] for t in ("O", "0", "OO", "OO")]):
            result = notes.measure(self.image, PAIR)
        self.assertEqual(result["regions"][0]["status"], "disagree")
        self.assertEqual(
            [r["reason"] for r in result["glyph"]["unaligned"]],
            ["uncertain_reading", "possible_join_or_split"],
        )
        self.assertEqual(result["glyph"]["comparisons"], [])
        self.assertTrue(result["consistency"][0]["uncertain"])

    def test_unavailable_ocr_keeps_visual_data(self):
        with patch.object(ocr_tool, "extract", side_effect=FileNotFoundError):
            r = notes.measure(self.image, dict(PAIR, tools=["typography"], boxes=[BOX]))
        self.assertTrue(r["warnings"])
        self.assertEqual(r["regions"][0]["status"], "unreadable")
        self.assertEqual(r["regions"][0]["typography"]["baseline_y"], 28)
        self.assertNotIn("unit", r)

    def test_typography_geometry(self):
        boxes = [[1, 5, 12, 25], [14, 5, 23, 25], [24, 3, 31, 13], [50, 5, 60, 25], [62, 20, 71, 30]]
        t = notes.typography_tool.measure([dict(box=box) for box in boxes])
        self.assertEqual(t["baseline_y"], 25)
        self.assertEqual(
            [f["kind"] for f in t["candidates"]],
            ["superscript_or_mark", "wide_gap_before", "subscript_or_descender"],
        )

    def test_scientific_units(self):
        units = notes.unit_tool
        self.assertTrue(units.parse("Temperature (°C)")["expected_dimension_match"])
        self.assertFalse(units.parse("Temperature (mA)")["expected_dimension_match"])
        self.assertTrue(units.parse("Current density [mA cm⁻²]")["expected_dimension_match"])
        for pair in (("1 mA", "1000 μA"), ("1 mF cm⁻²", "1 mF/cm²"), ("0 °C", "273.15 K")):
            self.assertTrue(units.analyze(readings(*pair))["comparisons"][0]["equivalent"])
        self.assertFalse(units.analyze(readings("1 mA", "1 MA"))["comparisons"][0]["equivalent"])
        self.assertTrue(units.analyze(readings("2 mA", "2000 pA"))["comparisons"][0]["uncertain"])
        self.assertFalse(units.analyze(readings("1 mm", "1 s"))["comparisons"][0]["same_dimension"])
        for t in ("?", "V ** 2500", "abc()", "mA/cm^", "1 pA^-9 pA^-9 pA^-9"):
            self.assertIsNone(units.parse(t))

    def test_formula_checks_and_optional_recognizer(self):
        tool = notes.formula_tool
        self.assertFalse(tool.check(r"f(x)=x_{i}^{2}")["flags"])
        self.assertIn("unpaired_opener", tool.check("f(x")["flags"])
        self.assertIn("missing_script", tool.check("x^{}")["flags"])
        self.assertIn("operator_context", tool.check("α+β=")["flags"])
        p = dict(kind="formula", boxes=[BOX], tools=["formula"])
        with (
            patch.object(ocr_tool, "extract", return_value=[token("x^")]),
            patch.object(tool, "_model") as model,
        ):
            notes.measure(self.image, p)
            model.assert_not_called()
            model.return_value.predict.return_value = [{"rec_formula": "x^{2}"}]
            region = notes.measure(self.image, p, pp_formula=True)["regions"][0]
            self.assertEqual(region["formula"]["latex"]["scripts"], ["^{2}"])
            self.assertIn("missing_script", region["formula"]["ocr"]["flags"])
            model.side_effect = ImportError
            fallback = notes.measure(self.image, p, pp_formula=True)
            self.assertTrue(fallback["warnings"])
            self.assertIn("ocr", fallback["regions"][0]["formula"])

    def test_label_pairs(self):
        for first, second, kind in (
            ("Encoder", "Encodcr", "near_match"),
            ("01", "O1", "confusable"),
            ("mA", "MA", "case_or_variant"),
        ):
            row = notes.notation_consistency_tool.compare(readings(first, second))[0]
            self.assertEqual(row["kind"], kind)
            self.assertEqual(len(row["edits"]), 1)
        self.assertFalse(notes.notation_consistency_tool.compare(readings("Encoder", "Output")))

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "install requirements-notation-lora.txt")
    def test_training_targets_and_no_source_labels(self):
        from science_image.notation.examples import CASES, pairs

        with patch.object(ocr_tool, "extract", return_value=[]):
            for i, case in enumerate(CASES):
                first, second = pairs(i)
                p = notes.plan(first[2])
                keys = [f"TEXT{n + 1}" for n in range(len(p["boxes"]))]
                _, items = observation(second[2], keys)
                self.assertTrue(all(e["direction"] == "neutral" for e in items))
                self.assertEqual(len(second[0]), 3 if keys else 2)
                self.assertEqual(len(items), {"axes": 2, "other": 0}.get(case, 1))

    def test_tools_only_and_default(self):
        blank = dict(checked="未见文字", observations=[])
        final = [dict(reviews=[]), dict(label="uncertain", evidence_ids=[], explanation="无法归因")]

        class Base:
            model, backend = "base", "test"

            def __init__(self, replies):
                self.replies = iter(replies)

            def ask(self, *args):
                return json.dumps(next(self.replies))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.png"
            self.image.save(path)
            with patch.object(ocr_tool, "extract", return_value=[token("O")]) as extract:
                default = run(ImageViews(path, profile="paper"), Base([blank] * 4 + final))
                self.assertNotIn("notation", default["image"])
                self.assertEqual(default["calls"], 6)
                extract.assert_not_called()
                model = Base([blank, blank, PAIR, blank, blank] + final)
                enabled = run(ImageViews(path, profile="paper"), model, notation_tools=True)
                self.assertEqual(enabled["calls"], 7)
                self.assertIsNone(enabled["image"]["notation"]["adapter"])
                self.assertEqual(extract.call_count, 4)

    def test_http_only_notation_adapter_and_three_adapters(self):
        blank = dict(checked="未见目标", observations=[])
        verdict = dict(label="uncertain", evidence_ids=[], explanation="无法归因")
        for all_three in (True, False):
            model = HttpModel(
                "base",
                "http://localhost",
                notation_lora="a3",
                encoding_lora="a1" if all_three else None,
                connections_lora="a2" if all_three else None,
            )
            prior = (
                [
                    dict(chart="other", x_scale="none", y_scale="none", plot=BOX, tools=[]),
                    blank,
                    dict(diagram="other", roi=BOX, nodes=[], tools=[]),
                    blank,
                ]
                if all_three
                else [blank, blank]
            )
            if all_three and not all(importlib.util.find_spec(k) for k in ("networkx", "scipy")):
                continue
            expected = ["a1", "a1", "a2", "a2"] if all_three else ["base", "base"]
            items = [
                dict(
                    region=f"TEXT{i}",
                    location=f"第{i}处",
                    finding="可见字符",
                    direction="neutral",
                    alternative="正常排版",
                )
                for i in (1, 2)
            ]
            review = [dict(id=f"E{i}", status="keep", direction="neutral", reason="吻合") for i in (1, 2)]
            replies = iter(
                prior
                + [
                    {},
                    PAIR,
                    dict(checked="两处文字", observations=items),
                    blank,
                    dict(reviews=review),
                    verdict,
                    dict(label="real", explanation="弱倾向"),
                ]
            )
            seen = []

            def send(req, seen=seen, replies=replies, **kwargs):
                seen.append(json.loads(req.data))
                reply = {"choices": [{"message": {"content": json.dumps(next(replies))}}]}
                return io.BytesIO(json.dumps(reply).encode())

            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "secret-source.png"
                self.image.save(path)
                with (
                    patch("science_image.model.urlopen", send),
                    patch.object(ocr_tool, "extract", return_value=[]),
                ):
                    report = run(ImageViews(path, profile="paper"), model, binary=True)
            self.assertEqual([s["model"] for s in seen], expected + ["a3"] * 3 + ["base"] * 4)
            self.assertNotIn(path.name, str(seen))
            self.assertEqual(report["image"]["notation"]["adapter"], "a3")
            self.assertEqual(len(report["candidates"]), 2)
            self.assertEqual(report["image"]["boxes_xyxy"]["TEXT2"], [(50, 0, 100, 40)])
            self.assertIn("text_edge_measurement", report["image"])
            self.assertEqual(len(seen[-5]["messages"][1]["content"]), 4)
            self.assertEqual(report["verdict"]["label"], "uncertain")

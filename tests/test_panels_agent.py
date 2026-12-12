"""Offline coverage for Agent 4 measurements, tool planning and adapter routing."""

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

AVAILABLE = all(importlib.util.find_spec(k) for k in ("cv2", "skimage", "scipy"))
if AVAILABLE:
    from science_image import panels
    from science_image.encoding import ocr_tool
    from science_image.panels.examples import CASES, pairs, render


def sample(name):
    return render(CASES.index(name))


@unittest.skipUnless(AVAILABLE, "install requirements-panels.txt")
class PanelTests(unittest.TestCase):
    def measure(self, case, *, auto=False):
        image, p, _ = sample(case)
        if auto:
            p["panels"] = []
        with patch.object(ocr_tool, "extract", return_value=[]):
            result = panels.measure(image, p)
        json.dumps(result, allow_nan=False)
        return result

    def test_validation_and_empty_plan(self):
        im, p, _ = sample("grid")
        for changes in (
            dict(kind="x"),
            dict(tools=["shell"]),
            dict(tools=[]),
            dict(panels=[{}] * 13),
            dict(panels=[p["panels"][0]] * 2),
            dict(panels=[dict(box=[0, 0, 1001, 5])]),
            dict(panels=[dict(box=[0, 0, float("nan"), 6])]),
            dict(panels=[dict(box=[2, 1, 1, 2])]),
            dict(panels=[dict(box=[False, 1, 2, 3])]),
            dict(panels=[dict(role="run", box=[1, 1, 9, 9])]),
            dict(focus=[1, 2, 3, 4]),
        ):
            with self.assertRaises(ValueError):
                panels.plan(dict(p, **changes))
        self.assertEqual(panels.routes(dict(tools=["consistency"])), list(panels.TOOLS))
        with patch.object(ocr_tool, "extract") as extract:
            r = panels.measure(im, sample("other")[1])
            self.assertEqual(r["tools"], [])
            self.assertEqual(r["details"], {})
            extract.assert_not_called()
            panels.measure(im, dict(p, tools=["layout"]))
            extract.assert_not_called()

    def test_auto_layout_and_unoccupied_cell(self):
        layout = self.measure("grid", auto=True)["layout"]
        self.assertEqual((layout["rows"], layout["cols"]), (2, 2))
        self.assertEqual(len(layout["panels"]), 4)
        self.assertTrue(all(p["source"] == "contour" for p in layout["panels"]))
        r = self.measure("gap", auto=True)
        (gap,) = r["layout"]["unoccupied"]
        self.assertEqual((gap["row"], gap["col"]), (2, 2))
        self.assertEqual(r["details"]["GAP"], [gap["box"]])
        self.assertFalse(self.measure("irregular")["layout"]["unoccupied"])

    def test_missing_proposal_does_not_imply_missing_panel(self):
        im, p, _ = sample("grid")
        result = panels.measure(im, dict(p, panels=p["panels"][:3], tools=["layout"]))
        self.assertFalse(result["layout"]["unoccupied"])

    def test_two_word_ground_truth_heading(self):
        image = Image.new("RGB", (160, 150), "white")
        bodies = [dict(id="P1", box=[10, 45, 150, 135])]
        tokens = [
            ocr_tool.token("Ground", [18, 17, 79, 37], 0.9),
            ocr_tool.token("Truth", [85, 17, 137, 37], 0.85),
        ]
        panels.panel_label_tool.assign(image, bodies, tokens)
        self.assertEqual(bodies[0]["title_role"], "gt")

    def test_reference_pair(self):
        result = self.measure("reference")
        self.assertEqual(result["links"][0]["relation"], "result_to_reference")
        self.assertNotIn("matches", result)

    def test_blank_overlap_and_missing_ocr(self):
        im, p, _ = sample("empty")
        with patch.object(ocr_tool, "extract", side_effect=FileNotFoundError):
            r = panels.measure(im, p)
        self.assertTrue(r["warnings"])
        self.assertIn("near_blank", [f["kind"] for f in r["review"]])
        self.assertTrue(any(m["status"] != "measured" for m in r["matches"]))
        r = self.measure("overlap")
        self.assertTrue(r["layout"]["overlaps"])
        self.assertNotIn("whole", r["matches"][0])

    def test_assigned_indices_missing_duplicate_and_order(self):
        im, p, _ = sample("grid")
        boxes = panels.panel_layout_tool.detect(im, p["panels"])["panels"]
        words = []
        for item, label in zip(boxes, ["(a)", "(d)", "(b)", "(b)"], strict=True):
            x, y, u, _ = item["box"]
            cx = (x + u) // 2
            words.append(ocr_tool.token(label, [cx - 10, y - 28, cx + 10, y - 10], 0.96))
        labels = panels.panel_label_tool.assign(im, boxes, words)
        self.assertEqual(labels["duplicates"], {"b": ["P3", "P4"]})
        self.assertEqual(labels["missing_between"], ["c"])
        self.assertTrue(labels["out_of_order"])

    def test_legend_colour_candidate(self):
        image = Image.new("RGB", (400, 200), "white")
        draw = ImageDraw.Draw(image)
        words = []
        for x, c in ((20, "red"), (230, "blue")):
            draw.rectangle((x, 50, x + 149, 180), fill="gray")
            draw.rectangle((x + 26, 22, x + 45, 40), fill=c)
            words.append(ocr_tool.token("Target", [x + 48, 22, x + 103, 40], 0.97))
        with patch.object(ocr_tool, "extract", side_effect=[words, []]):
            r = panels.measure(image, dict(kind="mixed", panels=[], tools=["consistency"]))
        self.assertIn("swatch_change", [item["kind"] for item in r["review"]])

    def test_transform_and_local_copy(self):
        for case, mirror, rotation in [("mirror", True, 0), ("rotated", False, 90), ("shared", False, 0)]:
            m = self.measure(case)["matches"][0]["whole"]
            self.assertEqual(m["mirror_x"], mirror)
            self.assertEqual(m["ccw_degrees"], rotation)
            self.assertGreater(m["ssim"], 0.98)
        match = self.measure("partial")["matches"][0]
        self.assertGreaterEqual(match["local"]["inliers"], 6)
        self.assertLess(match["whole"]["ssim"], 0.5)
        a, b = match["local"]["matched_xyxy"]
        self.assertLess(a[2], b[0])

    def test_input_output_vs_shared_control(self):
        check = self.measure("swap")
        self.assertEqual(
            [x["pair"] for x in check["links"] if x["relation"] == "input_to_result"],
            [["P1", "P2"], ["P3", "P4"]],
        )
        self.assertEqual(sum(r["kind"] == "cross_row_match" for r in check["review"]), 2)
        control = self.measure("control")
        self.assertFalse(any(r["kind"] == "cross_row_match" for r in control["review"]))
        self.assertTrue(all("alternative" in r for r in control["review"]))

    def test_zoom_and_mask(self):
        good = self.measure("zoom")
        bad = self.measure("wrong_zoom")
        self.assertGreater(good["registrations"][0]["focus_iou"], 0.85)
        self.assertLess(bad["registrations"][0]["focus_iou"], 0.4)
        self.assertIn("zoom_location", [r["kind"] for r in bad["review"]])
        self.assertIn("FOCUS", bad["details"])
        self.assertGreater(self.measure("mask")["registrations"][0]["mask_edge_support"], 0.9)
        self.assertLess(self.measure("shift")["registrations"][0]["mask_edge_support"], 0.25)

    def test_training_targets(self):
        with patch.object(ocr_tool, "extract", return_value=[]):
            for i, case in enumerate(CASES):
                planning, inspection = pairs(i)
                panels.plan(planning[2])
                _, rows = observation(inspection[2], ["ALL", "PANELS", "GAP", "FOCUS"])
                for row in rows:
                    if row["region"] != "ALL":
                        self.assertIn('"' + row["region"] + '":[[', inspection[1])
                self.assertTrue(all(x["direction"] == "neutral" for x in rows))
                self.assertEqual(len(rows), {"other": 0, "swap": 2, "control": 2}.get(case, 1))
                if case == "wrong_zoom":
                    self.assertEqual(len(inspection[0]), 3)
                    self.assertIn("FOCUS", inspection[1])

    def test_aliases_and_modes(self):
        for alias in ("base", "a", "b", "c"):
            with self.assertRaises(ValueError):
                HttpModel(
                    "base",
                    "http://localhost",
                    encoding_lora="a",
                    connections_lora="b",
                    notation_lora="c",
                    panels_lora=alias,
                )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.png"
            sample("other")[0].save(path)
            for profile, mode in (("paper", "direct"), ("microscopy", "agents")):
                with self.assertRaises(ValueError):
                    run(ImageViews(path, profile=profile), object(), mode=mode, panels_tools=True)

    def http(self, adapters, tools):
        image, p, _ = sample("swap")
        blank = dict(checked="已查", observations=[])
        model = HttpModel("base", "http://localhost/v1", **adapters)
        replies = []
        for option, plan in [
            (
                "encoding_lora",
                dict(chart="other", plot=[0, 0, 1000, 1000], x_scale="none", y_scale="none", tools=[]),
            ),
            ("connections_lora", dict(diagram="other", roi=[0, 0, 1000, 1000], tools=[], nodes=[])),
            ("notation_lora", dict(kind="other", boxes=[], tools=[])),
        ]:
            if option in adapters:
                replies.append(plan)
            replies.append(blank)
        enabled = tools or "panels_lora" in adapters
        if enabled:
            replies.extend([{}, p])
        pair = (
            [
                dict(
                    region="PANELS",
                    location="左上和右下",
                    finding="纹理重复",
                    direction="neutral",
                    alternative="重复样本",
                ),
                dict(
                    region="ALL",
                    location="上排",
                    finding="样本不同",
                    direction="neutral",
                    alternative="处理改变外观",
                ),
            ]
            if enabled
            else []
        )
        replies.extend(
            [
                dict(checked="面板", observations=pair),
                dict(
                    reviews=[
                        dict(id=f"E{i + 1}", status="keep", direction="neutral", reason="可复核")
                        for i in range(len(pair))
                    ]
                ),
                dict(label="uncertain", evidence_ids=[], explanation="不足"),
                dict(label="real", explanation="弱倾向"),
            ]
        )
        seen = []

        def send(req, **kwargs):
            seen.append(json.loads(req.data))
            answer = {"choices": [{"message": {"content": json.dumps(replies.pop(0))}}]}
            return io.BytesIO(json.dumps(answer).encode())

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "private-source.png"
            image.save(path)
            with (
                patch.object(ocr_tool, "extract", return_value=[]),
                patch("science_image.model.urlopen", send),
            ):
                report = run(ImageViews(path, profile="paper"), model, binary=True, panels_tools=tools)
        self.assertNotIn(path.name, str(seen))
        self.assertIn("whitespace", report["image"])
        if enabled:
            self.assertEqual(report["image"]["panels"]["adapter"], adapters.get("panels_lora"))
            self.assertEqual(len(report["candidates"]), 2)
            self.assertIn("PANELS", report["image"]["boxes_xyxy"])
            self.assertEqual(len(seen[-4]["messages"][1]["content"]), 4)
        else:
            self.assertNotIn("panels", report["image"])
        return [s["model"] for s in seen]

    def test_default_and_tool_only(self):
        self.assertEqual(self.http({}, False), ["base"] * 7)
        self.assertEqual(self.http({}, True), ["base"] * 9)

    def test_only_panels_adapter(self):
        self.assertEqual(self.http(dict(panels_lora="p"), False), ["base"] * 3 + ["p"] * 3 + ["base"] * 3)

    @unittest.skipUnless(
        all(importlib.util.find_spec(k) for k in ("pint", "rapidfuzz", "networkx")),
        "requires all four sets of tools",
    )
    def test_four_adapters_retry_and_base_review(self):
        seen = self.http(
            dict(encoding_lora="a", connections_lora="b", notation_lora="c", panels_lora="p"), False
        )
        self.assertEqual(seen, ["a"] * 2 + ["b"] * 2 + ["c"] * 2 + ["p"] * 3 + ["base"] * 3)

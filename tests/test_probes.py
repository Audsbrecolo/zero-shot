"""Synthetic controls, checkpoint recovery and offline policy wiring."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from science_image import probes
from science_image.checkpoints import Checkpoints
from science_image.pipeline import run, measured_observation
from science_image.views import ImageViews
from test_decision import Model, SMALL, page, row, blind


def bars(counts):
    im = Image.new("RGB", (400, 230), "white")
    draw = ImageDraw.Draw(im)
    for i, col in enumerate(("blue", "green", "red")):
        draw.rectangle((30 + 90 * i, 10, 50 + 90 * i, 20), fill=col)
    for i, k in enumerate(counts):
        for j in range(k):
            x = 50 + i * 150 + j * 20
            draw.rectangle(
                (x, 70 + j * 20, x + 14, 200),
                fill=("blue", "green", "red", "orange")[j],
            )
    return im


class ProbeTests(unittest.TestCase):
    def test_repeatable_count_and_matching_controls(self):
        for counts in ([3, 3], [3, 4], [2, 2]):
            m = probes.scan(bars(counts))
            b = m["bars"]
            self.assertEqual(b["counts"], counts)
            self.assertEqual(len(b["legend"]), 3)
            seeds = list(probes.leads(m, "encoding"))
            self.assertEqual(len(seeds), int(counts != [3, 3]))
            if seeds:
                self.assertEqual(seeds[0]["direction"], "neutral")
                self.assertEqual(len(seeds[0]["comparison_boxes"]), 2)
        self.assertIsNone(probes.scan(Image.new("RGB", (300, 180), "gray"))["bars"])

    def test_white_is_diagnostic_only(self):
        for c, ratio in [(0, None), (254, 0.0), (255, 1.0)]:
            m = probes.scan(Image.new("RGB", (90, 90), (c, c, c)))
            self.assertEqual(m["background"]["ratio_255"], ratio)
            self.assertFalse(list(probes.leads(m, "encoding")))
            self.assertFalse(list(probes.leads(m, "connections")))

    def test_oval_peer_check_and_text_veto(self):
        im = Image.new("RGB", (380, 240), "white")
        d = ImageDraw.Draw(im)
        for x in (60, 160, 260):
            d.ellipse((x, 80, x + 32, 112), fill="skyblue")
        d.line((92, 96, 160, 96), fill="black", width=3)
        m = probes.scan(im)
        self.assertEqual(sum(n["review"] for n in m["nodes"]), 1)
        m["free_tips"] = [dict(tip=[10, 10], box=[1, 1, 20, 20])]
        probes.mask_text(m, [dict(box=[5, 6, 14, 15], confidence=0.91)])
        self.assertEqual(
            [r["kind"] for r in probes.facts(m, "connections")], ["empty_ring"]
        )
        route = probes.route(dict(roles=["notation"]), m)
        self.assertIn("connections", route["roles"])

    def test_placeholder_and_tool_floor(self):
        with self.assertRaises(ValueError):
            measured_observation(dict(checked="核对范围", observations=[]), ["ALL"])
        p = probes.require(dict(tools=["ocr"]), "ocr", "geometry", "consistency")
        self.assertEqual(p["tools"], ["ocr", "geometry", "consistency"])
        self.assertEqual(probes.automatic_text([], (80, 80))["boxes"], [])
        plan = probes.automatic_text(
            [dict(box=[0, 0, 20, 15], text="ABC", confidence=0.91)], (80, 80)
        )
        self.assertIn("glyph", plan["tools"])

    def test_tool_before_model_and_resume_through_reward(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            f = root / "irrelevant-label.png"
            bars([3, 4]).save(f)
            v = ImageViews(f, profile="paper")

            def checkpoint():
                return Checkpoints(root, v.info["sha256"], {"policy": "tool_first"})

            a = checkpoint()
            with patch(
                "science_image.views.measure_text_edges",
                return_value=dict(words=[], edges=[], status="ok", threshold_px=5),
            ):
                with self.assertRaises(AssertionError):
                    run(
                        v,
                        Model([]),
                        decision_options=SMALL,
                        policy="tool_first",
                        checkpoint=a,
                    )
            disk = json.loads((a.path / "pixel_probes.json").read_text())
            self.assertEqual(disk["leads"][0]["origin_fact"], "encoding.0.probe.1")
            chart = dict(
                chart="bar",
                plot=[50, 200, 915, 875],
                tools=["ocr"],
                x_scale="category",
                y_scale="linear",
            )
            rev = dict(
                row("E1", direction="neutral"),
                source_ids=["encoding.0.probe.1"],
                tool="supports",
                basis="unknown",
                alternative_status="na",
            )
            model = Model(
                [
                    dict(kinds=["chart"], reason="axes"),
                    chart,
                    page(),
                    dict(kind="other", tools=[], boxes=[]),
                    page(),
                    blind("E1"),
                    dict(reviews=[rev]),
                ]
            )
            with patch.object(
                probes, "scan", side_effect=AssertionError("must restore")
            ):
                result = run(
                    v,
                    model,
                    decision_options=SMALL,
                    policy="tool_first",
                    checkpoint=checkpoint(),
                )
            self.assertIn("consistency", result["image"]["encoding"]["tools"])
            self.assertEqual(result["verdict"]["label"], "uncertain")
            self.assertEqual(len(result["candidates"]), 1)
            self.assertTrue(all(f.name not in text for text, n in model.log))
            data = json.loads((a.path / "purification_round_0.json").read_text())
            self.assertEqual(data["rewards"], {"E1": 0.0})
            self.assertEqual(
                data["measurements"][0]["facts"]["encoding.0.probe.1"]["value"][
                    "counts"
                ],
                [3, 4],
            )
            self.assertEqual(checkpoint().completed()["verdict"], result["verdict"])

"""Signal checks use synthetic pixels. Protocol tests use scripted model responses."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from science_image.generation_trace import (
    autocorrelation_tool,
    frequency_tool,
    measure,
    noise_residual_tool,
    patch_statistics_tool,
    semantic_mask_tool,
    trace_reliability_tool,
)
from science_image.pipeline import run
from science_image.views import ImageViews
from score_images import score


def texture():
    y, x = np.mgrid[:160, :160]
    wave = np.sin(2 * np.pi * (x / 8 + y / 16))
    noise = np.random.default_rng(1).normal(0, 2, wave.shape)
    return Image.fromarray((128 + 43 * wave + noise).astype("uint8"))


class TraceTests(unittest.TestCase):
    def test_flat_small_and_grid_have_no_evidence(self):
        for size in (16, 128):
            result = measure(Image.new("RGB", (size, size), "white"))
            self.assertEqual(result["status"], "insufficient_texture")
            self.assertFalse(result["candidates"])
            json.dumps(result, allow_nan=False)
        flat = np.full((32, 32), 255, dtype=np.uint8)
        residual, stats = noise_residual_tool.extract(flat)
        self.assertEqual(stats["std"], 0)
        self.assertIsNone(frequency_tool.measure(residual))
        self.assertIsNone(autocorrelation_tool.measure(residual))
        grid = np.random.default_rng(2).integers(200, 230, (128, 128), dtype=np.uint8)
        grid[::8, :] = 0
        result = measure(Image.fromarray(grid))
        self.assertEqual(result["summary"]["excluded"], {"straight_transition": 21})

    def test_known_frequencies_and_lags(self):
        residual, stats = noise_residual_tool.extract(np.array(texture())[:128, :128])
        self.assertAlmostEqual(float(residual.mean()), 0, places=5)
        self.assertGreater(stats["mad"], 0)
        self.assertLess(residual.min(), 0)
        freq = frequency_tool.measure(residual)
        self.assertIn(freq["peak_xy"], ([0.125, 0.0625], [-0.125, -0.0625]))
        corr = autocorrelation_tool.measure(residual)
        dx, dy = corr["lag_xy"]
        self.assertEqual((2 * dx + dy) % 16, 0)
        self.assertGreater(corr["peak"], 0.7)

    def test_shift_and_merge(self):
        result = measure(texture())
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["mask"]["mode"], "pixel_only")
        self.assertGreater(result["summary"]["stable"], 1)
        self.assertEqual([item["id"] for item in result["candidates"]], ["T1"])
        self.assertEqual(result["candidates"][0]["direction"], "neutral")
        self.assertEqual(sum(s["measured"] for s in result["scales"].values()), result["summary"]["measured"])
        for patch in result["patches"]:
            if patch.get("check") == "stable":
                self.assertNotEqual(patch["box"], patch["shifted"]["box"])
        self.assertIsNone(trace_reliability_tool.shifted([0, 0, 32, 32], (32, 32)))
        json.dumps(result, allow_nan=False)

    def test_noise_and_different_peaks(self):
        noise = np.random.default_rng(7).integers(0, 256, (128, 128), dtype=np.uint8)
        self.assertEqual(measure(Image.fromarray(noise))["status"], "no_stable_pattern")

        def patch(x, f):
            return {"box": [x, 0, x + 64, 64], "frequency": {"peak_xy": [f, 0], "peak_ratio": 30}}

        a, b, c, d = patch(0, 0.125), patch(64, -0.125), patch(32, 0.25), patch(128, 0.25)
        self.assertEqual(trace_reliability_tool.select([a, b, c, d]), [a, d])

    def test_bounded_native_sampling(self):
        boxes = list(patch_statistics_tool.boxes(10800, 3600))
        self.assertEqual(len(boxes), 256)
        self.assertEqual(boxes[-1][2:], [10800, 3600])
        self.assertEqual(len(set(map(tuple, boxes))), len(boxes))

    def test_coordinates_and_panel_interior(self):
        info = {
            "encoding": {
                "plot": [5, 5, 155, 155],
                "ocr": [{"box": [12, 12, 17, 17]}],
                "geometry": [{"samples": [[24, 12], [44, 12]]}],
            },
            "connections": {
                "frame": {"origin": [60, 80], "scale": [2, 3]},
                "nodes": [{"box": [4, 5, 10, 10]}],
                "paths": [{"polyline": [[15, 5], [30, 5]], "width_px": 1}],
                "arrows": [{"tip": [35, 5], "wings": [[30, 2], [30, 8]]}],
            },
            "notation": {"regions": [{"box": [32, 44, 50, 72]}]},
            "panels": {
                "layout": {"panels": [{"box": [85, 20, 145, 80], "title": {"box": [95, 10, 113, 17]}}]}
            },
        }
        mask, meta = semantic_mask_tool.build(texture(), info)
        self.assertEqual(set(meta["sources"]), set(info))
        for x, y in [
            (5, 125),
            (14, 14),
            (35, 12),
            (73, 104),
            (108, 95),
            (123, 95),
            (44, 55),
            (112, 20),
            (98, 14),
        ]:
            self.assertTrue(mask[y, x], (x, y))
        self.assertFalse(mask[50, 110])
        self.assertTrue(mask[10, 10])  # OCR padding extends two pixels beyond the word.
        self.assertFalse(mask[9, 9])

    def test_mask_is_exclusion_not_filled_pixels(self):
        im = texture()
        before = im.tobytes()
        result = measure(im, {"notation": {"regions": [{"box": [0, 0, *im.size]}]}})
        counts = result["summary"]
        self.assertEqual(counts["excluded"], {"masked": counts["sampled"]})
        self.assertFalse(result["candidates"])
        self.assertEqual(im.tobytes(), before)


class ScriptedModel:
    model = backend = "offline"

    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def ask(self, system, prompt, images):
        self.requests.append((prompt, len(images)))
        return json.dumps(next(self.replies))


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "private_name.png"
        texture().save(self.path)
        self.views = ImageViews(self.path, profile="paper")
        self.empty = {"checked": "无可核对文本", "observations": []}
        self.review = {"id": "T1", "status": "keep", "direction": "ai_generated", "reason": "有纹理"}
        self.choice = {"label": "ai_generated", "evidence_ids": ["T1"], "explanation": "仅有纹理"}

    def test_neutral_guard_and_binary(self):
        model = ScriptedModel(
            [self.empty] * 4
            + [{"reviews": [self.review]}, self.choice, {"label": "real", "explanation": "二选一"}]
        )
        report = run(self.views, model, trace_tools=True, binary=True)
        self.assertEqual(report["verdict"]["label"], "uncertain")
        self.assertEqual(report["reviews"][0]["direction"], "neutral")
        self.assertIn("T1", report["format_notes"])
        self.assertEqual(model.requests[4][1], 2)
        self.assertIn("TRACE1", report["image"]["boxes_xyxy"])
        self.assertNotIn("TRACE1", self.views.boxes)
        self.assertNotIn("generation_trace", self.views.info)
        self.assertIn("T1", model.requests[5][0])
        self.assertNotIn("局部残差", model.requests[6][0])
        self.assertNotIn(self.path.name, str(model.requests))
        self.assertEqual(report["calls"], 7)
        json.dumps(report, allow_nan=False)

    def test_dropped_measurement_does_not_reach_verdict(self):
        for status in ("drop", "unsure"):
            model = ScriptedModel(
                [self.empty] * 4
                + [
                    {"reviews": [dict(self.review, status=status, direction="neutral")]},
                    dict(self.choice, label="uncertain", evidence_ids=[]),
                ]
            )
            report = run(self.views, model, trace_tools=True)
            self.assertEqual(report["calls"], 6)
            self.assertNotIn("T1", model.requests[-1][0])
            self.assertNotIn("局部残差", model.requests[-1][0])

    def test_kept_with_independent_evidence(self):
        item = dict(
            region="TL", location="左上", finding="数值矛盾", alternative="双轴", direction="ai_generated"
        )
        model = ScriptedModel(
            [dict(self.empty, observations=[item])]
            + [self.empty] * 3
            + [
                {
                    "reviews": [
                        dict(self.review, id="E1", reason="核对数值"),
                        dict(self.review, direction="neutral"),
                    ]
                },
                dict(self.choice, evidence_ids=["E1", "T1"]),
            ]
        )
        report = run(self.views, model, trace_tools=True)
        self.assertEqual(report["verdict"]["label"], "ai_generated")
        self.assertEqual([r["id"] for r in report["candidates"]], ["E1", "T1"])
        self.assertEqual(report["calls"], 6)

    def test_default_unchanged_and_mode_guard(self):
        model = ScriptedModel(
            [self.empty] * 4 + [{"reviews": []}, dict(self.choice, label="uncertain", evidence_ids=[])]
        )
        report = run(self.views, model)
        self.assertNotIn("generation_trace", report["image"])
        self.assertEqual(report["calls"], 6)
        with self.assertRaises(ValueError):
            run(self.views, model, trace_tools=True, mode="direct")
        with self.assertRaises(ValueError):
            run(ImageViews(self.path), model, trace_tools=True)

    def test_cli_without_model(self):
        dest = self.path.with_suffix(".json")
        cli = [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "detect.py"),
            str(self.path),
            "--trace-only",
        ]
        result = subprocess.run(cli + ["--out", str(dest)], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(dest.read_text(encoding="utf-8"))
        self.assertEqual(report["calls"], 0)
        self.assertNotIn("verdict", report)
        self.assertEqual(report["image"]["generation_trace"]["status"], "review")
        csv_path = self.path.with_suffix(".csv")
        csv_path.write_text(
            f"image,label,report,source\n{self.path.name},real,{dest.name},chart\n", encoding="utf8"
        )
        with self.assertRaisesRegex(ValueError, "没有来源预测"):
            score(csv_path)
        for option in ("--binary", "--trace-tools", "--panels-tools"):
            self.assertNotEqual(subprocess.run(cli + [option], capture_output=True, timeout=30).returncode, 0)

    @unittest.skipUnless(
        all(
            importlib.util.find_spec(k) for k in ("cv2", "skimage", "scipy", "pint", "networkx", "rapidfuzz")
        ),
        "requires all four sets of paper tools",
    )
    def test_four_plans_feed_mask_without_an_extra_model_call(self):
        Image.new("RGB", (320, 160), "white").save(self.path)
        plans = [
            dict(
                chart="line",
                x_scale="linear",
                y_scale="linear",
                plot=[10, 10, 495, 950],
                colorbar=None,
                tools=["ocr"],
            ),
            dict(diagram="network", roi=[500, 0, 1000, 1000], nodes=[[610, 100, 790, 400]], tools=["node"]),
            dict(kind="term", boxes=[[150, 300, 300, 400]], tools=["text_region"]),
            dict(
                kind="grid",
                panels=[{"box": [5, 5, 485, 985]}, {"box": [515, 5, 995, 985]}],
                focus=None,
                tools=["layout"],
            ),
        ]
        model = ScriptedModel(
            [r for p in plans for r in (p, self.empty)]
            + [{"reviews": []}, dict(self.choice, label="uncertain", evidence_ids=[])]
        )
        with mock.patch("science_image.encoding.ocr_tool.extract", return_value=[]):
            report = run(
                ImageViews(self.path, profile="paper"),
                model,
                encoding_tools=True,
                connections_tools=True,
                notation_tools=True,
                panels_tools=True,
                trace_tools=True,
            )
        result = report["image"]["generation_trace"]
        self.assertEqual(set(result["mask"]["sources"]), {"encoding", "connections", "notation", "panels"})
        self.assertEqual(result["status"], "insufficient_texture")
        self.assertEqual(report["calls"], 10)
        self.assertNotIn("T1", model.requests[-1][0])

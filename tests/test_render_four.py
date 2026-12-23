"""Rendering controls and fixed four-role integration without downloaded weights."""

import csv
from dataclasses import replace
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw
from test_decision import SMALL, Model, blind, page, row

import batch_detect
from science_image import render_four, rendering
from science_image.checkpoints import Checkpoints
from science_image.decision.evidence_fusion import components
from science_image.evidence_log import save_evidence
from science_image.pipeline import run
from science_image.purification.grounding import evaluate
from science_image.views import ImageViews


def shapes(count=12):
    im = Image.new("RGB", (330, 140), "white")
    d = ImageDraw.Draw(im)
    for i in range(count):
        x = 12 + 24 * i
        d.rectangle([x, 22, x + 9, 37], outline="black", width=2)
    d.line([10, 90, 290, 90], fill="black", width=2)
    return im


def plan():
    full = [0, 0, 1000, 1000]
    return [
        {
            "chart": "other",
            "x_scale": "none",
            "y_scale": "none",
            "plot": full,
            "tools": [],
        },
        {"kind": "other", "panels": [], "focus": None, "tools": []},
        page(),
        {"diagram": "other", "roi": full, "nodes": [], "tools": []},
        page(),
        {"kind": "other", "boxes": [], "tools": []},
        page(),
        page(),
    ]


def checked(key, kind, status="keep"):
    return dict(
        row(key, direction="neutral", status=status),
        tool="supports",
        source_ids=["notation.0.render." + kind],
        basis="unknown",
        alternative_status="na",
    )


class RenderTests(unittest.TestCase):
    def test_nearest_neighbours_and_every_edge(self):
        m = rendering.measure(shapes())
        self.assertEqual(m["comparable_regions"], 12)
        # Float32 accumulation can leave a small residual for identical patches.
        self.assertAlmostEqual(m["q10"], 0.0, delta=1e-5)
        self.assertTrue(all(p["raw_gray"]["equal"] == 160 for p in m["pairs"]))
        self.assertTrue(all(p["raw_gray"]["max_abs"] == 0 for p in m["pairs"]))
        self.assertIsNone(m["fixed40"]["q10"])
        self.assertEqual(len(m["pairs"]), 12)
        self.assertTrue(all(x["first"] != x["second"] for x in m["pairs"]))
        self.assertEqual(m["edge_std"], 0)
        self.assertEqual(len(m["windows"]), m["edge_count"])
        for window in m["windows"]:
            self.assertEqual(len(window["samples"]), 24)
            x, y, u, v = window["box"]
            self.assertEqual((u - x, v - y), (24, 2))
            self.assertEqual(window["samples"], [255] * 24)
        self.assertEqual(
            set(m["controls"]), {"resize75", "jpeg90", "white248", "resize73_jpeg80"}
        )
        self.assertEqual(len(list(render_four.render_facts(m))), 2)

    def test_missing_is_not_zero(self):
        m = rendering.measure(shapes(9))
        self.assertIsNone(m["repeat_score_x1000"])
        self.assertEqual(len(m["pairs"]), 9)
        self.assertEqual(len(list(render_four.render_facts(m))), 1)
        blank = rendering.measure(Image.new("RGB", (8, 8), "white"))
        self.assertIsNone(blank["edge_std"])
        self.assertIsNone(blank["repeat_score_x1000"])
        self.assertFalse(list(render_four.render_facts(blank)))
        json.dumps(blank, allow_nan=False)

    def test_attribution_needs_correct_source_and_trace_is_auxiliary(self):
        for role, key in (
            ("notation", "notation.0.render.repeat"),
            ("generation_trace", "generation_trace.0.trace.T1"),
        ):
            item = {
                "id": "E1",
                "role": role,
                "region": "ALL",
                "origin_fact": key,
                "boxes_xyxy": [[0, 0, 10, 10]],
                "comparison_boxes": [[0, 0, 10, 10]],
                "original_size": (30, 30),
            }
            fact = {
                "role": role,
                "size": [30, 30],
                "reliable": True,
                "value": {"box": [0, 0, 10, 10]},
            }
            for ref in [key, "wrong"]:
                rev = dict(
                    row("E1"), basis="artifact", tool="supports", source_ids=[ref]
                )
                _, result = evaluate(item, {"visible": True}, rev, [], {ref: fact}, {})
                self.assertEqual(
                    result["discrimination"],
                    0.5 if role == "notation" and ref == key else 0,
                )

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.file = self.root / "unseen-source-label.png"
        shapes().save(self.file)
        self.v = ImageViews(self.file, profile="paper")
        for target, ret in (
            (
                "science_image.views.measure_text_edges",
                {"words": [], "edges": [], "status": "ok", "threshold_px": 5},
            ),
            ("science_image.encoding.ocr_tool.extract", []),
        ):
            ctx = patch(target, return_value=ret)
            ctx.start()
            self.addCleanup(ctx.stop)

    def checkpoint(self):
        return Checkpoints(self.root, self.v.info["sha256"], {"policy": "render_four"})

    def pipeline(self, model):
        return run(
            self.v,
            model,
            checkpoint=self.checkpoint(),
            policy="render_four",
            decision_options=replace(SMALL, render_judge="strict"),
        )

    def test_recover_blind_read_and_preserve_dropped_history(self):
        root = self.checkpoint().path
        with self.assertRaises(AssertionError):
            self.pipeline(Model([]))
        self.assertTrue((root / "rendering.json").is_file())
        model = Model(plan() + [blind("E1", "E2")])
        with self.assertRaisesRegex(AssertionError, "Unexpected call 对照"):
            self.pipeline(model)
        for key in render_four.ROLES:
            self.assertTrue((root / ("agent_" + key + ".json")).is_file())
        self.assertNotIn(self.file.stem, str(model.log))
        self.assertTrue(any("repeat_score_x1000" in text for text, _ in model.log))
        self.assertTrue(any("color_patches" in text for text, _ in model.log))
        m = Model(
            [{"reviews": [checked("E1", "repeat"), checked("E2", "edge", "drop")]}]
        )
        with patch("science_image.rendering.measure", side_effect=AssertionError):
            report = self.pipeline(m)
        self.assertEqual(len(m.log), 1)
        self.assertEqual(report["verdict"]["label"], "uncertain")
        self.assertEqual(report["agent_names"].keys(), render_four.ROLES.keys())
        self.assertEqual(components(report["purification"])["E2"], ["E1", "E2"])
        self.assertEqual(report["reviews"][0]["fact_reward"], 1.0)
        self.assertEqual(report["reviews"][0]["source_reward"], 0.0)
        log = json.loads(
            (root / "purification_round_0.json").read_text(encoding="utf-8")
        )
        self.assertEqual(log["fact_rewards"], {"E1": 1.0, "E2": 1.0})
        self.assertEqual(log["rewards"], {"E1": 0.0, "E2": 0.0})
        path = save_evidence(self.checkpoint().completed(), self.root / "result.json")
        lines = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sum(r["record_type"] == "render_pair" for r in lines), 12)
        leads = [r for r in lines if r["record_type"] == "candidate"]
        self.assertEqual(leads[1]["history"][0]["after_graph"]["status"], "drop")
        self.assertFalse(leads[1]["cited"])
        self.assertEqual(len(leads[0]["boxes_xyxy"]), 2)
        self.assertTrue(all(r["image_sha256"] == self.v.info["sha256"] for r in lines))

    def test_batch_cached_rebuild_and_separate_binary(self):
        out = self.root / "results"
        model = Model(
            plan()
            + [
                blind("E1", "E2"),
                {"reviews": [checked("E1", "repeat"), checked("E2", "edge")]},
                {"label": "real", "explanation": "forced"},
            ]
        )
        argv = [
            "batch_detect.py",
            str(self.root),
            "--output-dir",
            str(out),
            "--decision",
            "enhanced",
            "--policy",
            "render_four",
            "--render-judge", "strict",
            "--binary",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(batch_detect, "LocalModel", return_value=model) as init,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(batch_detect.main(), 0)
            with open(out / "summary.csv", encoding="utf-8-sig") as f:
                entry = next(csv.DictReader(f))
            self.assertEqual(entry["label"], "uncertain")
            self.assertEqual(entry["binary_label"], "real")
            self.assertEqual(entry["comparable_regions"], "12")
            ledger = out / entry["evidence_file"]
            data = ledger.read_bytes()
            ledger.unlink()
            self.assertEqual(batch_detect.main(), 0)
            self.assertEqual(ledger.read_bytes(), data)
            init.assert_called_once()

    def test_empty_checked_recovery_preserves_seeds_and_checkpoint(self):
        seq = plan()
        seq[6:7] = [dict(checked="", observations=[])] * 2
        m = Model(seq + [blind("E1", "E2")])
        with self.assertRaisesRegex(AssertionError, "Unexpected call 对照"):
            self.pipeline(m)
        self.assertFalse(any('"checked":""' in text for text, _ in m.log))
        saved = json.loads((self.checkpoint().path / "agent_notation.json").read_text(encoding="utf8"))
        self.assertEqual(saved["checked"], "检查摘要无效，待复核")
        self.assertTrue(saved["format_notes"])
        self.assertEqual([c["origin_fact"] for c in saved["candidates"]],
                         ["notation.0.render.repeat", "notation.0.render.edge"])
        self.assertTrue(all(c["direction"] == "neutral" for c in saved["candidates"]))

    def test_checked_recovery_and_pagination_guards(self):
        from science_image.evidence import collect
        from science_image.pipeline import measured_observation, recover_measured

        def collect_page(data):
            def ask(name, prompt, images, validate, salvage, **kw):
                result = salvage(data)
                if not result:
                    raise ValueError("unrecoverable")
                return result[0]
            return collect(ask, "test", "", [], None, ["TL"], measured_observation, recover_measured)

        fact = dict(region="TL", location="左上", finding="灰色点", direction="neutral", alternative="尘点")
        for missing in ({}, {"checked": None}, {"checked": " "}, {"checked": []}, {"checked": "核对范围"}):
            with self.subTest(missing=missing):
                self.assertEqual(collect_page(dict(missing, observations=[fact])),
                                 ("检查摘要无效，待复核", [fact]))
                self.assertEqual(collect_page(dict(missing, observations=[{}, fact])),
                                 ("检查摘要无效，待复核", [fact]))
                self.assertEqual(collect_page(dict(missing, observations=[])),
                                 ("检查摘要无效，待复核", []))
        self.assertEqual(collect_page(dict(checked="看到灰色点", observations=[{}, fact])),
                         ("看到灰色点", [fact]))
        for bad in (dict(checked=""), dict(observations=[{}]), dict(observations=[], has_more=True),
                    dict(observations=[fact], has_more="false"), dict(observations=[dict(fact, box1000=[1,1,1,1])])):
            with self.assertRaises(ValueError):
                collect_page(bad)

    def test_no_skipping_on_blank_and_no_lora(self):
        Image.new("RGB", (100, 100), "white").save(self.file)
        self.v = ImageViews(self.file, profile="paper")
        m = Model(plan())
        m.encoding_lora = "forbidden"
        with self.assertRaises(ValueError):
            self.pipeline(m)
        m.encoding_lora = None
        report = self.pipeline(m)
        self.assertEqual(list(report["inspections"]), list(render_four.ROLES))
        self.assertEqual(report["candidates"], [])
        self.assertEqual(report["verdict"]["label"], "uncertain")
        self.assertNotIn("图类调度", report["attempts"])
        self.assertFalse(m.replies)

    def test_fixed_pool_is_repeatable_and_raw_crops_must_match_in_size(self):
        import numpy as np

        grid = Image.new("RGB", (330, 560), "white")
        for j in range(4):
            grid.paste(shapes(), (0, 140 * j))
        a = rendering.measure(grid)
        self.assertEqual(a["fixed40"]["valid_trials"], 32)
        self.assertEqual(a["fixed40"], rendering.measure(grid)["fixed40"])
        gray = np.array([[20, 225, 30, 220]], dtype="uint8")
        self.assertEqual(
            rendering.pixel_difference(gray, [0, 0, 2, 1], [2, 0, 4, 1]),
            {"equal": 0, "pixels": 2, "mean_abs": 7.5, "max_abs": 10},
        )
        self.assertIsNone(rendering.pixel_difference(gray, [0, 0, 2, 1], [2, 0, 3, 1]))

    def test_more_than_one_candidate_per_kind(self):
        from science_image import policy, probes

        rows = [
            {
                "tip": [x, 10],
                "box": [x, 10, x + 2, 13],
                "empty_box": [x + 8, 10, x + 10, 13],
            }
            for x in (10, 60)
        ]
        data = {"free_tips": rows, "nodes": []}
        self.assertEqual(len(list(probes.leads(data, "connections"))), 1)
        many = list(probes.leads(data, "connections", all_matches=True))
        self.assertEqual(
            [e["origin_fact"] for e in many],
            ["connections.0.probe.1", "connections.0.probe.2"],
        )
        pairs = [
            {
                "first": {"box": [0, 0, 5, 9]},
                "second": {"box": [n, 0, n + 5, 9]},
                "char": "A",
                "contour_changed": True,
            }
            for n in range(10, 60, 10)
        ]
        notes = {"glyph": {"comparisons": pairs}}
        self.assertEqual(
            len(
                list(
                    policy.measurement_leads(
                        "notation", notes, (80, 80), all_matches=True
                    )
                )
            ),
            5,
        )

    def test_generation_trace_reaches_purification(self):
        from test_generation_trace import texture

        texture().save(self.file)
        self.v = ImageViews(self.file, profile="paper")
        with self.assertRaises(AssertionError):
            self.pipeline(Model(plan()))
        # Force a positive model response for the actual measured frequency.
        root = self.checkpoint().path
        trace = json.loads(
            (root / "agent_generation_trace.json").read_text(encoding="utf-8")
        )
        self.assertTrue(trace["candidates"])
        item = trace["candidates"][0]
        self.assertEqual(item["origin_fact"], "generation_trace.0.trace.T1")
        self.assertEqual(item["id"], "E1")
        key = item["id"]
        raw = dict(
            row(key),
            tool="supports",
            source_ids=[item["origin_fact"]],
            basis="artifact",
        )
        report = self.pipeline(Model([blind(key), {"reviews": [raw]}]))
        self.assertEqual(report["reviews"][0]["direction"], "neutral")
        self.assertEqual(report["reviews"][0]["source_reward"], 0.0)
        self.assertEqual(
            report["purification"]["history"][key][0]["raw_review"]["direction"],
            "ai_generated",
        )
        self.assertEqual(report["verdict"]["label"], "uncertain")

    def test_resume_second_round_without_replaying_first(self):
        first = checked("E1", "repeat")
        first.update(visual="unclear", alternative_status="unresolved", status="unsure")
        with self.assertRaises(AssertionError):
            self.pipeline(
                Model(
                    plan()
                    + [blind("E1", "E2"), {"reviews": [first, checked("E2", "edge")]}]
                )
            )
        m = Model([blind("E1"), {"reviews": [checked("E1", "repeat")]}])
        report = self.pipeline(m)
        self.assertEqual(len(m.log), 2)
        self.assertEqual(len(report["purification"]["history"]["E1"]), 2)
        self.assertEqual(len(report["purification"]["history"]["E2"]), 1)
        for i in (0, 1):
            saved = json.loads(
                (self.checkpoint().path / f"purification_round_{i}.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                saved["fact_rewards"],
                report["purification"]["rounds"][i]["fact_rewards"],
            )
            self.assertEqual(
                saved["rewards"], report["purification"]["rounds"][i]["source_rewards"]
            )

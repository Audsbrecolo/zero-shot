"""Offline checks. Model fixtures never download checkpoints or make predictions."""

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import detect
from science_image.generation_trace import measure
from science_image.generation_trace.aeroblade_tool import (
    AeroBlade,
    _prepare,
    _reconstruct,
)
from science_image.pipeline import run
from science_image.views import ImageViews
from score_images import score


class FixedMeasurement:
    def measure(self, image):
        return dict(
            metric="lpips_vgg_2",
            seed=1,
            max_side=512,
            device="cpu",
            measured_size=list(image.size),
            original_size=list(image.size),
            models=[dict(name="sd1", error=0.01), dict(name="sd2", error=0.02)],
            best_model="sd1",
            min_error=0.01,
            score=-0.01,
        )


class Reviewer:
    backend = model = "test"

    def __init__(self, status):
        self.status = status
        self.requests = []

    def ask(self, system, prompt, images):
        self.requests.append((prompt, len(images)))
        if len(self.requests) <= 4:
            return json.dumps(dict(checked="无可用内容", observations=[]))
        if len(self.requests) == 5:
            row = dict(id="T_AE", status=self.status, direction="ai_generated", reason="假设误差较小")
            return json.dumps(dict(reviews=[row]))
        if self.status == "keep":
            return json.dumps(dict(label="ai_generated", evidence_ids=["T_AE"], explanation="只有重建误差"))
        return json.dumps(dict(label="uncertain", evidence_ids=[], explanation="证据不足"))


class AeroIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "private.png"
        Image.new("RGB", (99, 65), "white").save(self.path)

    def test_no_implicit_download_or_masked_reconstruction(self):
        im = Image.new("RGB", (99, 65), "white")
        base = measure(im)
        self.assertNotIn("aeroblade", base)
        runner = FixedMeasurement()
        with patch.object(runner, "measure", wraps=runner.measure) as called:
            data = measure(im, {"notation": {"regions": [{"box": [0, 0, 99, 65]}]}}, aeroblade=runner)
        called.assert_called_once_with(im)
        self.assertEqual(data["texture_status"], "insufficient_texture")
        self.assertEqual(data["summary"]["texture_candidates"], 0)
        self.assertEqual(data["summary"]["candidates"], 1)
        self.assertEqual(data["candidates"][0]["region"], "ALL")
        self.assertEqual(data["candidates"][0]["direction"], "neutral")
        self.assertEqual(data["aeroblade"]["score"], -0.01)
        json.dumps(data, allow_nan=False)

    def test_review_cannot_turn_a_distance_into_a_verdict(self):
        for status in ("keep", "drop", "unsure"):
            reviewer = Reviewer(status)
            views = ImageViews(self.path, profile="paper")
            report = run(views, reviewer, aeroblade=FixedMeasurement())
            self.assertNotIn("generation_trace", views.info)
            self.assertEqual(report["calls"], 6)
            self.assertEqual(report["verdict"]["label"], "uncertain")
            self.assertEqual(report["reviews"][0]["direction"], "neutral")
            self.assertIn("T_AE", reviewer.requests[4][0])
            self.assertEqual(reviewer.requests[4][1], 1)
            self.assertEqual("T_AE" in reviewer.requests[5][0], status == "keep")
            self.assertNotIn(self.path.name, str(reviewer.requests))

    def cli(self, *options):
        with (
            patch.object(sys, "argv", ["detect.py", str(self.path), *options]),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            return detect.main()

    @patch("science_image.generation_trace.aeroblade_tool.AeroBlade")
    def test_cli_is_opt_in_and_reusable(self, loader):
        loader.return_value = FixedMeasurement()
        target = self.path.with_suffix(".json")
        self.assertEqual(self.cli("--trace-only"), 0)
        loader.assert_not_called()
        with patch.object(detect, "LocalModel", side_effect=AssertionError("must not load Qwen")):
            self.assertEqual(self.cli("--trace-only", "--aeroblade", "--out", str(target)), 0)
        loader.assert_called_once_with(models=["sd1"], device="cpu", max_side=512)
        report = json.loads(target.read_text(encoding="utf8"))
        self.assertNotIn("verdict", report)
        self.assertEqual(report["image"]["generation_trace"]["aeroblade"]["min_error"], 0.01)
        self.assertEqual(self.cli("--trace-only", "--aeroblade-ae", "sd1", "--aeroblade-ae", "kd21"), 0)
        loader.assert_called_with(models=["sd1", "kd21"], device="cpu", max_side=512)

    def test_cli_rejects_incompatible_options_before_loading(self):
        for args in (
            ("--aeroblade", "--mode", "direct"),
            ("--aeroblade", "--profile", "microscopy"),
            ("--trace-only", "--aeroblade-device", "cpu"),
            ("--trace-only", "--aeroblade", "--aeroblade-max-side", "0"),
        ):
            self.assertEqual(self.cli(*args), 1)
        with self.assertRaises(ValueError):
            AeroBlade(models=["sd1", "sd1"])

    def test_no_mixing_ablations(self):
        manifest = self.path.with_suffix(".csv")
        rows = ["image,label,report,source"]
        for i in range(2):
            path = self.path.with_name(f"img{i}.png")
            Image.new("RGB", (128 + i, 128), "white").save(path)
            meta = ImageViews(path, profile="paper").info
            meta["generation_trace"] = {}
            if i:
                meta["generation_trace"]["aeroblade"] = FixedMeasurement().measure(
                    Image.new("RGB", (128, 128))
                )
            data = dict(
                model="model", backend="api", mode="agents", image=meta, verdict=dict(label="uncertain")
            )
            path.with_suffix(".json").write_text(json.dumps(data), encoding="utf8")
            rows.append(f"{path.name},real,{path.stem}.json,paper")
        manifest.write_text("\n".join(rows), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "分开统计"):
            score(manifest)

    def test_scale_preserves_aspect_and_small_inputs(self):
        self.assertEqual(_prepare(Image.new("L", (1000, 250)), 512).size, (512, 128))
        self.assertEqual(_prepare(Image.new("RGB", (99, 65)), 512).size, (99, 65))
        with self.assertRaises(ValueError):
            _prepare(Image.new("RGB", (1024, 20)), 512)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class Measurement(unittest.TestCase):
    def test_kl_sampling_for_odd_dimensions(self):
        import torch

        class KL:
            config = SimpleNamespace(block_out_channels=[1, 2, 4, 8])

            def encode(self, x):
                def sample(generator):
                    self.seed = generator.initial_seed()
                    return x

                return SimpleNamespace(latent_dist=SimpleNamespace(sample=sample))

            def decode(self, z):
                return SimpleNamespace(sample=z)

        ae = KL()
        x = torch.full((1, 3, 19, 25), 0.5)
        rec, size = _reconstruct(ae, x, torch)
        self.assertEqual(ae.seed, 1)
        self.assertEqual(size, [32, 24])
        self.assertEqual(rec.shape, x.shape)
        self.assertAlmostEqual(float(rec.mean()), 127 / 255, places=6)

    def test_vq_uses_continuous_latents_and_rejects_nan(self):
        import torch

        class VQ:
            config = SimpleNamespace(block_out_channels=[1])

            def encode(self, x):
                return SimpleNamespace(latents=x)

            def decode(self, z, force_not_quantize):
                self.forced = force_not_quantize
                return SimpleNamespace(sample=z)

        ae = VQ()
        _reconstruct(ae, torch.zeros((1, 3, 24, 24)), torch)
        self.assertTrue(ae.forced)
        with self.assertRaises(RuntimeError):
            _reconstruct(ae, torch.full((1, 3, 24, 24), torch.nan), torch)

    def test_lpips_second_layer_and_minimum(self):
        import torch

        runner = AeroBlade.__new__(AeroBlade)
        runner.device, runner.max_side = "cpu", 512
        runner.encoders = [({"name": "model1"}, None), ({"name": "model2"}, None)]
        errors = iter([0.05, 0.03, float("nan")])

        def metric(x, y, normalize, retPerLayer):
            self.assertTrue(normalize and retPerLayer)
            self.assertFalse(torch.is_grad_enabled())
            return torch.tensor([7.0]), [torch.tensor([0.6]), torch.tensor([next(errors)])]

        runner.metric = metric
        with patch(
            "science_image.generation_trace.aeroblade_tool._reconstruct", return_value=(None, [32, 32])
        ):
            result = runner.measure(Image.new("RGB", (32, 32)))
            self.assertAlmostEqual(result["min_error"], 0.03)
            self.assertAlmostEqual(result["score"], -0.03)
            self.assertEqual(result["best_model"], "model2")
            with self.assertRaises(RuntimeError):
                runner.measure(Image.new("RGB", (32, 32)))

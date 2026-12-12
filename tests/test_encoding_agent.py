"""Run with python -m unittest discover -s tests. No model downloads."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from science_image.model import HttpModel
from science_image.pipeline import run
from science_image.views import ImageViews

TOOLS = all(importlib.util.find_spec(k) for k in ("cv2", "skimage"))
if TOOLS:
    from science_image import encoding
    from science_image.encoding import axis_tool, chart2table_tool, color_tool, ocr_tool


def chart(chart="bar", scale="linear"):
    return dict(chart=chart, x_scale="category", y_scale=scale, plot=[200, 100, 900, 900],
                tools=["ocr", "axis", "geometry", "color", "chart2table", "consistency"])


@unittest.skipUnless(TOOLS, "install requirements-encoding.txt")
class EncodingTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (500, 500), "white")
        draw = ImageDraw.Draw(self.image)
        draw.line([(100, 50), (100, 450), (450, 450)], fill="black", width=2)
        draw.rectangle((185, 150, 215, 449), fill="blue")
        draw.rectangle((320, 250, 380, 449), fill="red")
        self.words = [ocr_tool.token(str(v), [64, y-7, 90, y+7], .99)
                      for y, v in [(50, 100), (250, 50), (450, 0)]]
        self.words += [ocr_tool.token("63", [190, 124, 210, 142], .97),
                       ocr_tool.token("50", [340, 224, 360, 242], .98)]

    def measure(self, p):
        with patch.object(ocr_tool, "extract", return_value=self.words):
            return encoding.measure(self.image, encoding.plan(p))

    def test_all_six_and_verified_deviation(self):
        data = self.measure(chart())
        self.assertEqual(data["tools"], list(encoding.TOOLS))
        self.assertEqual(len(data["chart2table"]["geometry_rows"]), 2)
        first, second = data["consistency"]["checks"]
        self.assertEqual(first["status"], "check_again")
        self.assertAlmostEqual(first["measured"], 75, delta=.6)
        self.assertEqual(second["status"], "consistent")
        self.assertIn("check_again", encoding.evidence_prompt(data))
        json.dumps(data, allow_nan=False)

    def test_special_axes_do_not_imply_conflicts(self):
        for scale in ("dual", "broken", "category", "log"):
            data = self.measure(chart(scale=scale))
            self.assertFalse(data["consistency"]["checks"])
            self.assertIsNone(data["chart2table"]["geometry_rows"][0]["y"])
        self.words.pop(0)
        self.assertFalse(self.measure(chart())["consistency"]["checks"])

    def test_log_and_bad_ticks(self):
        ticks = [{"pixel": 10*i, "value": 10**i, "unit": ""} for i in range(4)]
        axis = axis_tool.calibrate(ticks)
        self.assertEqual(axis["scale"], "log")
        self.assertAlmostEqual(axis_tool.value_at(axis, 15), 10**1.5)
        self.assertIsNone(axis_tool.value_at(axis, 60))
        ticks[2]["unit"] = "%"
        self.assertEqual(axis_tool.calibrate(ticks)["status"], "ambiguous")

    def test_colour_and_scale(self):
        im = Image.new("RGB", (20, 20), "red")
        ImageDraw.Draw(im).rectangle((0, 10, 19, 19), fill="blue")
        marks = [dict(id="M1", rgb=[0, 0, 255])]
        mapping = color_tool.compare(im, marks, [], [0, 0, 5, 20])["mapping"][0]
        self.assertGreaterEqual(mapping["offset_px"], 10)
        self.assertEqual(mapping["delta_e"], 0)

    def test_no_ocr_fabricates_no_values(self):
        with patch.object(ocr_tool, "extract", side_effect=FileNotFoundError):
            data = encoding.measure(self.image, chart())
        self.assertTrue(data["warnings"])
        self.assertFalse(data["consistency"]["checks"])

    def test_plan_validates_and_expands_dependencies(self):
        p = encoding.plan(dict(chart(), tools=["consistency"]))
        self.assertEqual(encoding.routes(p), ["ocr", "axis", "geometry", "consistency"])
        for invalid in (dict(tools=["shell"]), dict(plot=[0, 0, 0, 10]),
                        dict(plot=[1, float("nan"), 3, 4]), dict(y_scale="???")):
            with self.assertRaises(ValueError):
                encoding.plan(dict(chart(), **invalid))

    def test_pp_table_uses_pixel_only_input(self):
        with patch.object(chart2table_tool, "_model") as model:
            model.return_value.predict.return_value = [{"result": "X | Y\n1 | 4"}]
            self.assertEqual(chart2table_tool.transcribe(self.image), "X | Y\n1 | 4")
            self.assertEqual(Path(model.return_value.predict.call_args.kwargs["input"]["image"]).name,
                             "chart.png")

    def test_api_adapter_only_plans_and_reports_for_encoding(self):
        calls = []
        blank = dict(checked="未见可核对数值", observations=[])
        obs = dict(region="ALL", location="首柱", finding="标注63，实测约75",
                   direction="neutral", alternative="标注归属待确认")
        answers = iter([chart(), dict(checked="核对首柱", observations=[obs]),
                        blank, blank, blank, dict(reviews=[
                            dict(id="E1", status="keep", direction="neutral", reason="可核对")]),
                        dict(label="uncertain", evidence_ids=["E1"], explanation="原因待查")])

        def send(req, **kwargs):
            body = json.loads(req.data)
            calls.append(body)
            return Response(json.dumps(next(answers)))

        class Response:
            def __init__(self, msg):
                self.msg = msg

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read(self):
                return json.dumps({"choices": [{"message": {"content": self.msg}}]}).encode()

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"private-name.png"
            self.image.save(path)
            views = ImageViews(path, profile="paper")
            model = HttpModel("base", "http://localhost/v1", encoding_lora="chart-adapter")
            with patch.object(ocr_tool, "extract", return_value=self.words), patch("science_image.model.urlopen", send):
                report = run(views, model)
        self.assertEqual([c["model"] for c in calls], ["chart-adapter"]*2 + ["base"]*5)
        self.assertIn("check_again", str(calls[1]))
        self.assertNotIn("private-name", str(calls))
        self.assertEqual(report["calls"], 7)
        self.assertEqual(report["candidates"][0]["role"], "encoding")
        self.assertEqual(report["image"]["encoding"]["adapter"], "chart-adapter")

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "install requirements-encoding-lora.txt")
    def test_synthetic_curriculum(self):
        from science_image.encoding.examples import render
        labels = [render(i)[1:] for i in range(9)]
        self.assertEqual({p["chart"] for p, _ in labels}, set(encoding.CHARTS))
        self.assertTrue({"log", "dual", "linear"}.issubset({p["y_scale"] for p, _ in labels}))
        self.assertTrue(all(x["direction"] == "neutral" for _, record in labels
                            for x in record["observations"]))

    @unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("peft", "torch", "matplotlib")),
                         "install requirements-encoding-lora.txt with PyTorch")
    def test_tiny_lora_isolation_and_reload(self):
        import torch
        from peft import PeftModel
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
        from science_image.encoding.train import attach
        from science_image.model import LocalModel
        config = Qwen3VLConfig(
            text_config=dict(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                             rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2]}),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, out_hidden_size=32,
                               num_heads=2, num_position_embeddings=64, deepstack_visual_indexes=[]),
            image_token_id=3, video_token_id=4, vision_start_token_id=5, vision_end_token_id=6)
        base = Qwen3VLForConditionalGeneration(config)
        weights = {k: v.clone() for k, v in base.state_dict().items()}
        net = attach(base, 2)
        params = [k for k, v in net.named_parameters() if v.requires_grad]
        self.assertTrue(params and all("language_model" in k and "lora_" in k for k in params))
        ids = torch.tensor([[10, 12, 14, 16]])
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=.01)
        net(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        opt.step()
        with tempfile.TemporaryDirectory() as path:
            net.save_pretrained(path)
            model = LocalModel.__new__(LocalModel)
            model.encoding_lora = path
            fresh = Qwen3VLForConditionalGeneration(config).eval()
            fresh.load_state_dict(weights)
            reference = fresh(input_ids=ids).logits.detach()
            model.network = PeftModel.from_pretrained(fresh, path, adapter_name="encoding").eval()
            model._generate = lambda *a: model.network(input_ids=ids).logits.detach()
            first = model.ask_encoding("", "", [])
            self.assertFalse(torch.equal(first, reference))
            self.assertTrue(torch.equal(model.ask("", "", []), reference))
            self.assertTrue(torch.equal(model.ask_encoding("", "", []), first))

"""Offline checks for graph recovery, review crops and isolated LoRA routing."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from science_image.model import HttpModel, LocalModel
from science_image.pipeline import run
from science_image.views import ImageViews

AVAILABLE = all(importlib.util.find_spec(x) for x in ("cv2", "scipy", "skimage", "networkx"))
if AVAILABLE:
    from science_image import connections as flow
    from science_image.connections.examples import CASES, pairs, render


@unittest.skipUnless(AVAILABLE, "install requirements-connections.txt")
class ConnectionTests(unittest.TestCase):
    def diagram(self, case, topology=True):
        image, plan, _ = render(CASES.index(case))
        if topology and plan["tools"]:
            plan["tools"] = ["topology"]
        with patch.object(flow.ocr_tool, "extract", return_value=[]):
            result = flow.measure(image, plan)
        json.dumps(result, allow_nan=False)
        return result

    def test_forward_reverse_double_and_no_head(self):
        for case, expected in [
            ("forward", [("N1", "N2")]),
            ("reverse", [("N2", "N1")]),
            ("both", [("N1", "N2"), ("N2", "N1")]),
        ]:
            r = self.diagram(case)
            self.assertEqual([(link["source"], link["target"]) for link in r["topology"]["links"]], expected)
        image, plan, _ = render(0)
        x, y = image.width - 124, image.height // 2
        plan["tools"] = ["topology"]
        d = ImageDraw.Draw(image)
        d.rectangle((x - 25, y - 14, x, y + 14), fill="white")
        d.line((x - 25, y, x, y), fill="black", width=2)
        with patch.object(flow.ocr_tool, "extract", return_value=[]):
            topo = flow.measure(image, plan)["topology"]
        self.assertTrue(topo["undirected"])
        self.assertFalse(topo["links"])

    def test_endpoint_only_plan_stops_before_graph(self):
        result = self.diagram("forward", topology=False)
        self.assertNotIn("topology", result)
        self.assertEqual(result["paths"][0]["end"]["node"], "N2")

    def test_vertical_flat_tip_has_direction(self):
        # Narrow shaft, flat four-pixel tip as in a rasterised Graphviz arrow.
        im = Image.new("RGB", (120, 180), "white")
        d = ImageDraw.Draw(im)
        for y in (10, 120):
            d.rectangle([15, y, 105, y + 45], outline="black", width=2)
        d.line((60, 56, 60, 106), fill="black", width=2)
        d.polygon([(54, 105), (58, 117), (61, 117), (65, 105)], fill="black")
        p = dict(diagram="flowchart", roi=[0, 0, 1000, 1000], nodes=[], tools=["topology"])
        with patch.object(flow.ocr_tool, "extract", return_value=[]):
            r = flow.measure(im, p)
        # Node IDs follow the detected contours, not the direction of the arrow.
        nodes = {n["id"]: n["box"] for n in r["nodes"]}
        (link,) = r["topology"]["links"]
        self.assertLess(nodes[link["source"]][3], nodes[link["target"]][1])
        self.assertGreater(r["arrows"][0]["direction"][1], 0.9)

    def test_crossings(self):
        plain = self.diagram("cross")
        self.assertEqual(plain["junctions"][0]["kind"], "uncertain")
        self.assertTrue(plain["junctions"][0]["alternatives"])
        self.assertFalse(plain["topology"]["links"])
        self.assertEqual(self.diagram("dot")["junctions"][0]["kind"], "marked_join")
        colors = self.diagram("colors")
        self.assertEqual(colors["junctions"][0]["kind"], "separate_colors")
        self.assertEqual(len({e["source"] for e in colors["topology"]["links"]}), 2)

    def test_direction_and_style_of_bent_paths(self):
        for case in ("curve", "elbow", "dashed"):
            r = self.diagram(case)
            self.assertEqual(len(r["topology"]["links"]), 1)
            path = r["paths"][0]
            self.assertEqual(path["direction"], "forward")
            if case == "dashed":
                self.assertGreaterEqual(path["gap_count"], 2)
            else:
                self.assertGreater(len(path["polyline"]), 3)

    def test_no_automatic_gap_bridge(self):
        r = self.diagram("gap")
        self.assertFalse(r["topology"]["links"])
        self.assertEqual(r["topology"]["review"][0]["reason"], "unmatched")
        self.assertGreater(r["paths"][0]["end"]["gap_px"], 20)
        self.assertIn("detail_xyxy", r)

    def test_branch_feedback_and_unresolved_merge(self):
        self.assertEqual(self.diagram("split")["topology"]["forks"][0]["kind"], "split")
        self.assertEqual(self.diagram("merge")["topology"]["forks"][0]["kind"], "unresolved")
        r = self.diagram("feedback")["topology"]
        self.assertIn(["N1", "N2"], r["cyclic_components"])
        self.assertEqual(r["review"], [])

    def test_reachability_parallel_and_merge(self):
        nodes = [dict(id=a, text=b) for a, b in zip("abcd", ["Input", "merge", "Output", "extra"])]

        def edge(i, u, v):
            return dict(
                id=i,
                start=dict(node=u, status="matched"),
                end=dict(node=v, status="matched"),
                direction="forward",
            )

        edges = [edge(1, "a", "b"), edge(2, "d", "b"), edge(3, "b", "c"), edge(4, "a", "b")]
        g = flow.topology_tool.analyze(nodes, edges, [])
        self.assertEqual(g["input_output"][0]["status"], "observed")
        self.assertIn(["a", "b", 2], g["parallel"])
        self.assertIn("merge", [f["kind"] for f in g["forks"]])
        g = flow.topology_tool.analyze(nodes, [edge(5, "c", "a")], [])
        self.assertEqual(g["input_output"][0]["status"], "reverse_only_observed")

    def test_non_diagram_and_invalid_plan(self):
        self.assertEqual(self.diagram("other")["tools"], [])
        p = render(0)[1]
        self.assertEqual(flow.routes(flow.plan(dict(p, tools=["topology"]))), list(flow.TOOLS))
        for invalid in (
            dict(tools=["shell"]),
            dict(roi=[0, 0, 0, 1]),
            dict(nodes=[[0, 0, 1001, 1]]),
            dict(roi=[0, 0, 400, 400]),
            dict(nodes=[[0, 0, float("nan"), 2]]),
        ):
            with self.assertRaises(ValueError):
                flow.plan(dict(p, **invalid))

    def test_crop_maps_back_to_original_and_missing_ocr(self):
        im, p, _ = render(CASES.index("gap"))
        img = Image.new("RGB", (im.width * 2, im.height * 2), "white")
        img.paste(im, (im.width, im.height))
        with patch.object(flow.ocr_tool, "extract", side_effect=FileNotFoundError):
            r = flow.measure(img, dict(p, nodes=[], roi=[500, 500, 1000, 1000]))
        self.assertTrue(r["warnings"])
        self.assertEqual(r["frame"]["origin"], list(im.size))
        self.assertGreater(r["detail_xyxy"][0], im.width)
        self.assertGreater(r["detail_xyxy"][1], im.height)

    def test_synthetic_tasks_have_valid_plans_and_no_source_labels(self):
        with patch.object(flow.ocr_tool, "extract", return_value=[]):
            for i in range(len(CASES)):
                plan, task = pairs(i)
                flow.plan(plan[2])
                for item in task[2]["observations"]:
                    self.assertEqual(item["direction"], "neutral")
                if CASES[i] == "gap":
                    self.assertEqual(len(task[0]), 3)
                    self.assertIn("CONNECT", task[1])

    def test_http_two_adapters_retry_detail_and_base_review(self):
        im, plan, _ = render(CASES.index("gap"))
        blank = dict(checked="未观察到", observations=[])
        observation = dict(
            region="CONNECT",
            location="箭头右侧",
            finding="箭头留白",
            alternative="有意留白",
            direction="neutral",
        )
        replies = iter(
            [
                dict(chart="other", x_scale="none", y_scale="none", plot=[0, 0, 1000, 1000], tools=[]),
                blank,
                {},
                plan,
                dict(checked="端点", observations=[observation]),
                blank,
                blank,
                dict(reviews=[dict(id="E1", status="keep", direction="neutral", reason="可见")]),
                dict(label="uncertain", evidence_ids=["E1"], explanation="无法归因"),
                dict(label="real", explanation="弱倾向"),
            ]
        )
        seen = []

        def send(req, **kwargs):
            from io import BytesIO

            seen.append(json.loads(req.data))
            reply = {"choices": [{"message": {"content": json.dumps(next(replies))}}]}
            return BytesIO(json.dumps(reply).encode())

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "private-source.png"
            im.save(f)
            views = ImageViews(f, profile="paper")
            model = HttpModel("base", "http://localhost/v1", encoding_lora="a1", connections_lora="a2")
            with (
                patch.object(flow.ocr_tool, "extract", return_value=[]),
                patch("science_image.model.urlopen", send),
            ):
                report = run(views, model, binary=True)
        self.assertEqual([r["model"] for r in seen], ["a1"] * 2 + ["a2"] * 3 + ["base"] * 5)
        self.assertNotIn("private-source", str(seen))
        self.assertEqual(report["candidates"][0]["region"], "CONNECT")
        self.assertIn("CONNECT", report["image"]["boxes_xyxy"])
        self.assertEqual(report["image"]["connections"]["adapter"], "a2")
        self.assertEqual(report["calls"], 10)
        self.assertEqual(len(seen[4]["messages"][1]["content"]), 4)
        self.assertEqual(report["verdict"]["label"], "uncertain")

    def test_connections_without_encoding_adapter(self):
        im, p, _ = render(CASES.index("other"))
        blank = dict(checked="没有图表", observations=[])

        class Model:
            model, backend, connections_lora = "base", "test", "flow"

            def __init__(self):
                self.base = iter(
                    [
                        blank,
                        blank,
                        blank,
                        dict(reviews=[]),
                        dict(label="uncertain", evidence_ids=[], explanation="无法确认"),
                    ]
                )
                self.flow = iter([p, blank])

            def ask(self, *args):
                return json.dumps(next(self.base))

            def ask_connections(self, *args):
                return json.dumps(next(self.flow))

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "data.png"
            im.save(path)
            report = run(ImageViews(path, profile="paper"), Model())
        self.assertNotIn("encoding", report["image"])
        self.assertEqual(report["image"]["connections"]["tools"], [])
        self.assertEqual(report["calls"], 7)

    def test_duplicate_aliases_and_incompatible_modes(self):
        for alias in ("base", "chart"):
            with self.assertRaises(ValueError):
                HttpModel("base", "http://localhost/v1", encoding_lora="chart", connections_lora=alias)
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "image.png"
            render(0)[0].save(f)
            for profile, mode in (("paper", "direct"), ("microscopy", "agents")):
                with self.assertRaises(ValueError):
                    run(ImageViews(f, profile=profile), object(), mode=mode, connections_tools=True)

    @unittest.skipUnless(
        all(importlib.util.find_spec(k) for k in ("torch", "peft", "matplotlib")),
        "install requirements-connections-lora.txt with PyTorch",
    )
    def test_two_real_peft_adapters_do_not_leak_into_base(self):
        import torch
        from peft import PeftModel
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        from science_image.encoding.train import attach

        cfg = Qwen3VLConfig(
            text_config=dict(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2]},
            ),
            vision_config=dict(
                depth=1,
                hidden_size=32,
                intermediate_size=64,
                out_hidden_size=32,
                num_heads=2,
                num_position_embeddings=64,
                deepstack_visual_indexes=[],
            ),
            image_token_id=3,
            video_token_id=4,
            vision_start_token_id=5,
            vision_end_token_id=6,
        )
        ids = torch.tensor([[7, 8, 9, 10]])
        with tempfile.TemporaryDirectory() as tmp:
            base = Qwen3VLForConditionalGeneration(cfg).eval()
            clean = base(input_ids=ids).logits.detach()
            names = ("encoding", "connections")
            for k, name in enumerate(names):
                net = attach(Qwen3VLForConditionalGeneration(cfg), 2)
                with torch.no_grad():
                    for param, value in net.named_parameters():
                        if "lora_B" in param:
                            value.fill_(0.05 * (k + 1))
                net.save_pretrained(Path(tmp) / name)
            m = LocalModel.__new__(LocalModel)
            m.encoding_lora, m.connections_lora = [str(Path(tmp) / n) for n in names]
            m.network = PeftModel.from_pretrained(base, m.encoding_lora, adapter_name="encoding")
            m.network.load_adapter(m.connections_lora, adapter_name="connections", is_trainable=False)
            m.network.eval()
            m._generate = lambda *args: m.network(input_ids=ids).logits.detach()
            args = ("", "", [])
            a = m.ask_encoding(*args)
            b = m.ask_connections(*args)
            self.assertFalse(torch.equal(a, b))
            self.assertFalse(torch.equal(b, clean))
            self.assertTrue(torch.equal(clean, m.ask(*args)))
            self.assertTrue(torch.equal(a, m.ask_encoding(*args)))
            self.assertTrue(torch.equal(b, m.ask_connections(*args)))
            self.assertFalse(any(p.requires_grad for p in m.network.parameters()))

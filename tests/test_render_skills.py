"""Exercise the actual discovery prompts and the boundary before purification."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from test_decision import Model, SMALL, page
from test_render_four import plan, shapes
from science_image import render_four
from science_image.pipeline import run
from science_image.views import ImageViews


class FourSkills(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "hidden-class-name.png"
        for target, value in (
            ("science_image.views.measure_text_edges",
             dict(words=[], edges=[], status="ok", threshold_px=5)),
            ("science_image.encoding.ocr_tool.extract", []),
        ):
            ctx = patch(target, return_value=value)
            ctx.start()
            self.addCleanup(ctx.stop)

    def inspect(self, image, model):
        image.save(self.file)
        return run(ImageViews(self.file, profile="paper"), model, policy="render_four",
                   decision_options=replace(SMALL, render_judge="strict"))

    def test_empty_scene_all_four_get_one_specialized_contract(self):
        model = Model(plan())
        report = self.inspect(Image.new("RGB", (100, 100), "white"), model)
        self.assertEqual(report["skill_version"], render_four.SKILL_VERSION)
        self.assertEqual(report["candidates"], [])
        self.assertEqual(report["verdict"]["label"], "uncertain")
        self.assertEqual(len(model.log), 8)  # Four planners and four examiners in this fixture.
        for role, cue in (("encoding", "相邻刻度"), ("connections", "反向追踪"),
                          ("notation", "闭孔"), ("generation_trace", "移位复测")):
            name = report["agent_names"][role]
            [prompt] = [p for p, _ in model.log if p.startswith("你负责" + name)]
            self.assertIn(cue, prompt)
            self.assertIn("工具没有提示时也要观察", prompt)
            self.assertIn("每页最多两条", prompt)
            self.assertNotIn("4 条", prompt)
            self.assertNotIn("核对范围", prompt)
            self.assertNotIn(self.file.stem, prompt)
            self.assertEqual('"ai_generated"' in prompt, role != "generation_trace")
            for key in ("checked", "observations", "region", "location", "finding",
                        "alternative", "direction", "anchor", "box1000", "has_more"):
                self.assertIn(key, prompt)

    def test_locations_only_and_dynamic_views(self):
        task = render_four.ROLES["notation"][1]
        prompt = render_four.prompt("notation", ["ALL", "TEXT2"], task)
        self.assertIn("ALL, TEXT2", prompt)
        seeds = [dict(origin_fact=f"note.{i}", comparison_boxes=[[1, 2, 4, 8]],
                      finding="untrusted finding", alternative="untrusted alternative",
                      location="untrusted OCR") for i in range(13)]
        contract = render_four.discovery_contract("notation", seeds)
        self.assertIn("note.11", contract)
        self.assertNotIn("note.12", contract)
        self.assertIn("[1,2,4,8]", contract)
        self.assertNotIn("untrusted", contract)
        self.assertEqual(len(seeds), 13)

    def test_agent_can_add_an_observation_without_a_tool_seed(self):
        replies = plan()
        replies[4] = dict(page(dict(
            region="ALL", location="上排左侧两个方框", anchor=None, box1000=None,
            finding="两框下缘均未接到下方横线，右侧同排框也有间隙。",
            alternative="可能是分隔线，未见指向框的箭头。", direction="neutral",
            origin_fact="forged", numeric={"score": 1},
        )), has_more=False)
        model = Model(replies)
        with patch("science_image.purification.purify", side_effect=StopIteration) as review:
            with self.assertRaises(StopIteration):
                self.inspect(shapes(), model)
        rows = review.call_args.args[1]
        [row] = [r for r in rows if r["role"] == "connections"]
        self.assertEqual(row["direction"], "neutral")
        self.assertNotIn("origin_fact", row)
        self.assertNotIn("numeric", row)
        self.assertEqual(row["finding"], replies[4]["observations"][0]["finding"])

    def test_render_measurements_survive_empty_agent_pages(self):
        model = Model(plan())
        with patch("science_image.purification.purify", side_effect=StopIteration) as review:
            with self.assertRaises(StopIteration):
                self.inspect(shapes(), model)
        rows = review.call_args.args[1]
        self.assertEqual([e["numeric"]["kind"] for e in rows], ["repeat", "edge"])
        [prompt] = [p for p, _ in model.log if p.startswith("你负责渲染一致性")]
        self.assertIn("repeat_score_x1000", prompt)
        self.assertIn("edge_std", prompt)
        for row in rows:
            self.assertIn(row["origin_fact"], prompt)
            self.assertNotIn(row["finding"].split("。")[0], prompt)

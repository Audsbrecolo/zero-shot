"""Scripted model replies for wiring tests. Scores never leave temporary directories."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import v7_investigate as queue
from science_image import main_agent as agent, encoding, connections, panels, notation
from science_image.decision import render_judge
from science_image.recovery import DEFAULTS


def decision(check="glyph", focus="P1", basis="image"):
    return dict(
        tasks=[dict(check=check, focus=focus)] if check else [], basis=basis, reason="测试专用独立提示"
    )


class Scripted:
    model = backend = "offline-test"

    def __init__(self, mode):
        self.mode = mode
        self.calls = []
        self.discoveries = []
        self.main_prompts = []

    def ask(self, system, prompt, images, **kwargs):
        self.calls.append(prompt[:16])
        if prompt.startswith(agent.SKILL):
            assert system == agent.SYSTEM and len(images) == 1
            assert "scifig125" not in prompt and "022.png" not in prompt and "ai_generated" not in prompt
            self.main_prompts.append(prompt)
            if self.mode == "fail":
                raise RuntimeError("device unavailable")
            if self.mode == "fallback":
                return "{}"
            if agent.FIRST in prompt:
                assert len(self.calls) == 1
                return json.dumps(decision())
            assert "首轮观察内容" in prompt
            if self.mode == "bad_review":
                return "{}"
            if self.mode == "stop":
                return json.dumps(decision(None, basis="stop"))
            return json.dumps(decision("edge", "BL", "notation"))
        for mod, key in [
            (encoding, "图表取证规划"),
            (connections, "连接关系规划"),
            (panels, "面板与对应关系规划"),
            (notation, "文字与符号规划"),
        ]:
            if prompt.startswith(mod.PLANNER):
                return json.dumps(DEFAULTS[key])
        assert "测试专用独立提示" not in prompt
        if prompt.startswith("你负责") and "checked" in prompt:
            self.discoveries.append((prompt, len(images)))
            return json.dumps(dict(checked="首轮观察内容", observations=[], has_more=False))
        if prompt.startswith(render_judge.PLAN):
            questions, _ = json.JSONDecoder().raw_decode(prompt[len(render_judge.PLAN) :])
            return json.dumps(
                dict(
                    focus=next(iter(questions)),
                    real="常规解释",
                    ai_generated="另一解释",
                    question="对象是否可比",
                )
            )
        if prompt.startswith(render_judge.JUDGE):
            return json.dumps(
                dict(
                    label="uncertain",
                    evidence_ids=[],
                    counter_ids=[],
                    comparability="unclear",
                    alternative_strength="unclear",
                    explanation="模拟结果",
                    alternative_analysis="模拟复核",
                )
            )
        return json.dumps(dict(label="real", explanation="测试占位"))


class Rules(unittest.TestCase):
    def test_bad_plans(self):
        catalog = {"P1": dict(kind="glyph")}
        for data in [
            None,
            {},
            decision("legend"),
            decision("path", "P7"),
            decision("texture", "P1"),
            decision("vote", "ALL"),
            decision(None),
            decision("term", ["xx"]),
            dict(decision(), label="real"),
            dict(decision(), tasks=[dict(check="glyph", focus="ALL"), dict(check="term", focus="BR")]),
        ]:
            with self.assertRaises(ValueError):
                agent.parse(data, [], catalog)
        for data in [
            decision("term", "ALL", "notation"),
            decision("edge", "BR", "encoding"),
            decision(None, basis="notation"),
            decision("path", "ALL", "stop"),
        ]:
            with self.assertRaises(ValueError):
                agent.parse(data, ["notation"], catalog)
        self.assertEqual(agent.parse(decision(None, basis="stop"), ["notation"], catalog)["tasks"], [])

    def test_no_scores(self):
        c = dict(role="notation", finding="重复字符", direction="SECRET", label="SECRET", sha256="SECRET")
        self.assertNotIn("SECRET", str(agent.briefing(["notation"], {"notation": "检查"}, [c])))

    def test_roles(self):
        self.assertEqual({r for r, _k, _d in agent.CHECKS.values()}, set(agent.ROLES))


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = next(r for r in queue.v7.samples() if r["file"] == "scifig125/022.png")
        cls.path = queue.v7.image_path(queue.v7.inputs(), cls.row)

    def test_grouped_only_uses_validated_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue, "ARM", "grouped"), patch.object(
            queue, "SEMANTIC", Path(tmp)
        ):
            d = dict(
                file=self.row["file"], sha256=self.row["sha256"], version=queue.v7.VERSION, checks=[]
            )
            for p in queue.v7.source(self.row)["pools"]:
                if not p["selected"]:
                    continue
                use = p["pool"] == "G1"
                d["checks"].append(
                    dict(
                        **p,
                        status="grouped" if use else "no_match",
                        reason="SECRET",
                        groups=[dict(ids=["C2", "C3", "C4", "C5"], role="y_tick")] if use else [],
                        excluded=["C1"] if use else [i["id"] for i in p["items"]]
                    )
                )
            f = Path(tmp) / (self.row["file"] + ".json")
            queue.v7.save(f, d)
            cat = queue.catalog(self.row)
            self.assertEqual(cat["P1"]["n"], 4)
            self.assertNotIn("SECRET", str(cat))
            self.assertEqual(len(cat), 1)
            d["sha256"] = "invalid"
            queue.v7.save(f, d)
            with self.assertRaises(ValueError):
                queue.catalog(self.row)

    def simulate(self, mode, tmp):
        fake = Scripted(mode)
        arm = "fixed" if mode == "fixed" else "prepared"
        with patch.object(queue, "OUT", Path(tmp) / mode), patch.object(
            queue, "ARM", arm
        ), contextlib.redirect_stdout(io.StringIO()):
            report = queue.investigate(
                self.row, self.path, queue.catalog(self.row), dict(mode=mode), fake
            )
            self.assertIn("decision", report)
            self.assertIn("purification", report)
            self.assertIn("binary_comparison", report)
            route = report["image"]["routing"]
            self.assertEqual(len(fake.discoveries), len(route["roles"]))
            if mode == "followup":
                self.assertEqual(route["roles"], ["notation", "generation_trace"])
                self.assertEqual(route["calls"], 2)
                self.assertIn("候选原图框", fake.discoveries[0][0])
                self.assertIn("BL 象限", fake.discoveries[1][0])
                self.assertNotIn("首轮观察内容", fake.discoveries[1][0])
                self.assertEqual(len(route["tools_only"]), 2)
                next(queue.OUT.rglob("final.json")).unlink()
                fake.calls.clear()
                again = queue.investigate(
                    self.row, self.path, queue.catalog(self.row), dict(mode=mode), fake
                )
                self.assertFalse(fake.calls)
                self.assertEqual(again["image"]["routing"], route)
                queue.pack(queue.v7.samples())
                with zipfile.ZipFile(next(queue.OUT.glob("*partial*.zip"))) as z:
                    self.assertIsNone(z.testzip())
                    self.assertIn("routing.csv", z.namelist())
                    self.assertFalse(any(i.endswith(".png") for i in z.namelist()))
                    self.assertIn(b"main_agent", z.read("reports/scifig125/022.png.evidence.jsonl"))
            elif mode == "stop":
                self.assertEqual(len(route["tools_only"]), 3)
            elif mode in ("fallback", "bad_review"):
                self.assertTrue(route["steps"][-1]["fallback"])
                self.assertEqual(set(route["roles"]), set(agent.ROLES))
                self.assertTrue(report["format_degraded"])
            elif mode == "fixed":
                self.assertFalse(fake.main_prompts)
            return report

    def test_queue_smoke_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue, "ARM", "prepared"), patch.object(
            queue, "OUT", Path(tmp) / "results"
        ), patch.object(queue.v7, "MODEL", Path(tmp)), patch.object(
            queue, "LocalModel", return_value=Scripted("stop")
        ) as loader, contextlib.redirect_stdout(
            io.StringIO()
        ):
            (Path(tmp) / "config.json").write_text("{}")
            queue.OUT.mkdir()
            queue.execute("smoke")
            queue.execute("smoke")
            loader.assert_called_once()
            report = queue.v7.read(queue.report_path(self.row))
            self.assertEqual(report["image"]["routing"]["roles"], ["notation"])
            self.assertIn("首轮观察内容", report["image"]["routing"]["review_input"][0]["checked"])
            queue.execute("summary")
            self.assertEqual(queue.v7.read(queue.OUT / "overview.json")["scifig125"]["pending"], 124)

    def test_preserve_original_measurements(self):
        with tempfile.TemporaryDirectory() as d:
            base = self.simulate("fixed", d)
            for mode in ["followup", "stop", "fallback", "bad_review"]:
                with self.subTest(mode=mode):
                    r = self.simulate(mode, d)
                    self.assertEqual(base["candidates"], r["candidates"])
                    self.assertEqual(base["image"]["generation_trace"], r["image"]["generation_trace"])

    def test_runtime_errors_not_replaced_by_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, "device unavailable"):
                self.simulate("fail", d)


if __name__ == "__main__":
    unittest.main(verbosity=2)

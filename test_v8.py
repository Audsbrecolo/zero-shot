import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from science_image.decision import v8
from science_image.recovery import InvalidReply
import v8_run as runner


class Rules(unittest.TestCase):
    def test_tools_and_weights(self):
        rows = [dict(id="E1", role="notation", numeric=dict(kind="repeat", score=.3)),
                dict(id="E2", role="notation", numeric=dict(kind="edge", score=-.2))]
        original, _ = v8.fuse(None, rows)
        self.assertEqual(original["label"], "ai_generated")
        checks = {e["id"]:dict(quality="unclear", pattern="none") for e in rows}
        audit, log = v8.fuse(None, rows, checks)
        self.assertEqual(audit["label"], original["label"])
        self.assertAlmostEqual(log["score"], .035)
        filtered, log = v8.fuse(None, rows, checks, {"E1":dict(status="drop"), "E2":dict(status="keep")})
        self.assertEqual(filtered["label"], "real")
        self.assertGreater(log["contributions"][0]["value"], 0)
        with self.assertRaises(InvalidReply):
            v8.fuse(None, rows, {})

    def test_no_direct_choice(self):
        item = dict(id="E1", quality="supported", pattern="break", detail="左上角横线断开", limit="可能有遮挡")
        self.assertIn("E1", v8.parse(dict(items=[item]), ["E1"]))
        for data in (dict(label="real"),dict(items=[item,item]),dict(items=[]),
                     dict(items=[dict(item,id="F1")]),dict(items=[dict(item,quality="unclear")])):
            with self.assertRaises(ValueError):
                v8.parse(data, ["E1"])

    def test_missing(self):
        blank = Image.new("RGB", (40,40))
        with self.assertRaises(InvalidReply):
            v8.fuse(blank, [])
        blank.putpixel((10,10), (255,255,255))
        label, audit = v8.fuse(blank, [])
        self.assertEqual(audit["outcome"], "weak_pixels")
        self.assertEqual(label["confidence"], "low")

    def test_metric(self):
        rows = [dict(truth="partial_ai",prediction="real",basis="tools"),
                dict(truth="real",prediction="real",basis="tools")]
        self.assertEqual(runner.measures(rows)["FN"], 1)
        self.assertEqual(runner.measures(rows)["balanced_accuracy"], .5)


class Pipeline(unittest.TestCase):
    def test_all(self):
        import v7_investigate as q
        from test_evidence_pipeline import Model
        class Mock(Model):
            def ask(self, system, prompt, images, **kw):
                if system == v8.SYSTEM:
                    self.calls.append("audit")
                    payload, _ = json.JSONDecoder().raw_decode(prompt[len(v8.TASK):])
                    return json.dumps(dict(items=[dict(id=x["id"], quality="unclear", pattern="none",
                            detail="局部笔画较细", limit="缩放影响清晰度") for x in payload]))
                return super().ask(system, prompt, images, **kw)
        row = next(r for r in q.v7.samples() if r["file"] == runner.SMOKE)
        image = q.v7.image_path(q.v7.inputs(), row)
        model = Mock("stop")
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(runner, OUT=Path(tmp), ACTIVE=v8.ARMS):
            runner.ck.save_report({}, runner.OUT/"config.json")
            for arm in v8.ARMS:
                doc = runner.investigate(row,image,q.catalog(row),{},model,arm)
                self.assertNotIn("实验二选一", doc["attempts"])
                if arm == "8.0":
                    self.assertFalse(model.calls)
                if arm == "8.3":
                    self.assertEqual(doc["purification"]["settings"]["purification_mode"], "active")
                runner.ck.save_report(doc, runner.path(row, arm))
            self.assertEqual(len(model.main_prompts), 2)
            model.calls.clear()
            runner.investigate(row,image,q.catalog(row),{},model,"8.2")
            self.assertFalse(model.calls)
            res = runner.evaluate(q.v7.samples(), True)
            self.assertEqual(res["paired"], 1)
            with zipfile.ZipFile(next(Path(tmp).glob("*.zip"))) as z:
                self.assertIn("metrics.csv", z.namelist())
                self.assertIn("自净化前后", z.read("comparison.html").decode())
                self.assertEqual(len(z.namelist()), 9)

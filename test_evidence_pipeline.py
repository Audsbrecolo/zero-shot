"""CPU integration using the V7 smoke image and scripted model replies."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import v7_investigate as queue
from science_image.decision import evidence_judge as j
from science_image.recovery import InvalidReply
from test_evidence_judge import answer
from test_main_agent import Scripted


class Model(Scripted):
    def ask(self, system, prompt, images, **kwargs):
        if system != j.SYSTEM:
            return super().ask(system, prompt, images, **kwargs)
        self.calls.append(prompt[:16])
        assert "022.png" not in prompt and "scifig125" not in prompt
        return json.dumps(answer(prompt, "tie_down") if self.mode == "stop" else {"label":"real"})


class Integration(unittest.TestCase):
    def setUp(self):
        self.row = next(r for r in queue.v7.samples() if r["file"] == "scifig125/022.png")
        self.path = queue.v7.image_path(queue.v7.inputs(), self.row)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.multiple(queue, OUT=Path(tmp.name), ARM="prepared", JUDGE="evidence"))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def run_once(self, fake):
        return queue.investigate(self.row, self.path, queue.catalog(self.row), {"judge":"evidence"}, fake)

    def test_export_and_replay(self):
        fake = Model("stop")
        report = self.run_once(fake)
        self.assertEqual(report["verdict"]["label"], "real")
        self.assertEqual(report["binary_comparison"]["basis"], "primary")
        self.assertNotIn("实验二选一", report["attempts"])
        self.assertIn("局部放大排序", report["attempts"])
        next(queue.OUT.rglob("final.json")).unlink()
        fake.calls.clear()
        self.assertEqual(self.run_once(fake)["verdict"], report["verdict"])
        self.assertEqual(fake.calls, [])
        queue.pack(queue.v7.samples())
        with zipfile.ZipFile(next(queue.OUT.glob("V7_evidence*partial*.zip"))) as z:
            self.assertIn(b"evidence_judge", z.read("reports/scifig125/022.png.evidence.jsonl"))
            result = json.loads(z.read("overview.json"))["scifig125"]
            self.assertEqual(result["basis"]["relative_rank"]["decided"], 1)
            self.assertEqual(result["confidence"]["low"]["coverage"], 1)
            self.assertEqual(result["pending"], 124)

    def test_invalid_replies_never_become_labels(self):
        with self.assertRaises(InvalidReply):
            self.run_once(Model("bad_review"))
        self.assertFalse(queue.report_path(self.row).exists())
        self.assertFalse(list(queue.OUT.rglob("final.json")))

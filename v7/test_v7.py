"""Offline checks. Never writes simulated predictions to the real output."""

import csv, json, re, tempfile, unittest, zipfile, io
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock
import run
import numpy as np
from consistency import measure, objects, semantic


class ManualFixture:
    count = 0

    def ask(self, system, prompt, images, max_tokens):
        self.count += 1
        assert (
            len(images) == 2
            and max_tokens > 0
            and not any(
                s in prompt for s in ["022.png", "scifig125", "truth", "ai_generated", "median_distance"]
            )
        )
        ids = re.findall(r'"(C[0-9]+)":', prompt)
        groups = []
        if "glyph / 0。" in prompt:
            assert ids == ["C1", "C2", "C3", "C4", "C5"]
            groups = [dict(role="y_tick", ids=ids[1:])]
            ids = ids[:1]
        return json.dumps(dict(groups=groups, excluded=ids, reason="分组接口测试"))


class TestV7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = next(r for r in run.samples() if r["file"] == "scifig125/022.png")
        cls.path = run.image_path(run.inputs(), cls.row)
        run.verify(cls.path, cls.row)
        cls.im = objects.read_image(cls.path)
        cls.pool = run.source(cls.row)["pools"][0]

    def test_frozen(self):
        self.assertEqual(len(run.samples()), 245)
        for row in run.samples():
            doc = run.source(row)
            self.assertEqual(set(row), {"file", "sha256", "candidate_sha256"})
            self.assertLessEqual(sum(p["selected"] for p in doc["pools"]), 6)
            for p in doc["pools"]:
                self.assertTrue(3 <= len(p["items"]) <= 12)
                for t in p["before"]["tests"]:
                    self.assertNotIn(t["target"], t["references"])
                    self.assertEqual(len(t["references"]), len(p["items"]) - 1)
                for c in p["items"]:
                    x, y, u, v = c["box"]
                    self.assertTrue(0 <= x < u <= doc["size"][0] and 0 <= y < v <= doc["size"][1])

    def test_invalid(self):
        good = dict(role="y_tick", ids=["C1", "C2", "C3"])
        for bad in [
            dict(groups=[good], excluded=x, reason="test")
            for x in (["C4", "C4"], ["C4"], ["C4", "C6"], ["C4", 5])
        ]:
            with self.assertRaises(ValueError):
                semantic.parse(bad, self.pool)
        for role in ["axis", "real", "ai_generated"]:
            with self.assertRaises(ValueError):
                semantic.parse(
                    dict(groups=[dict(good, role=role)], excluded=["C4", "C5"], reason="test"), self.pool
                )
        fake = Mock()
        fake.ask.return_value = "???"
        r = semantic.investigate(fake, self.im, self.pool)
        self.assertEqual((r["status"], r["calls"], r["groups"]), ("invalid_reply", 2, []))
        fake.ask.side_effect = RuntimeError("CUDA")
        with self.assertRaises(RuntimeError):
            semantic.investigate(fake, self.im, self.pool)

    def test_resume_export(self):
        model = ManualFixture()
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()):
            out = Path(t)
            first = run.run_one(self.row, self.path, model, out)
            calls = model.count
            self.assertEqual(calls, 3)
            self.assertEqual(run.run_one(self.row, self.path, model, out), first)
            self.assertEqual(model.count, calls)
            self.assertEqual(run.summary(out)["pending"], 244)
            run.pack(out)
            with zipfile.ZipFile(next(out.glob("V7_partial_*.zip"))) as z:
                self.assertIsNone(z.testzip())
                self.assertFalse(any(n.endswith((".png", ".safetensors")) for n in z.namelist()))
                table = list(csv.DictReader(io.StringIO(z.read("comparisons.csv").decode("utf-8-sig"))))
                row = next(item for item in table if item["target"] == "C3")
                self.assertEqual(len(table), 4)
                self.assertAlmostEqual(float(row["before"]), 0.05934, places=4)
                self.assertAlmostEqual(float(row["after"]), 0.0269, places=4)

    def test_retry(self):
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()):
            out = Path(t)
            bad = Mock()
            bad.ask.return_value = "bad"
            result = run.run_one(self.row, self.path, bad, out)
            self.assertEqual(result["status"], "degraded")
            model = ManualFixture()
            result = run.run_one(self.row, self.path, model, out, True)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(model.count, 3)

    def test_synthetic(self):
        mask = np.zeros((200, 250), np.uint8)
        for j in range(4):
            mask[40 + 20 * j : 180, 30 + 45 * j : 50 + 45 * j] = 1
        self.assertEqual(len(objects.simple_bars(mask)), 4)
        pool = dict(
            kind="bar",
            items=[dict(id=str(i), features={"width_px": x}) for i, x in enumerate([20, 20, 20, 25])],
        )
        result = measure.measure(pool, None, ["0", "1", "2", "3"])
        self.assertEqual(result["tests"][3]["metrics"]["width_px"]["deviation"], 5)
        self.assertEqual(measure.measure(pool, None, ["0", "1", "2"])["support"], "exploratory")


if __name__ == "__main__":
    unittest.main(verbosity=2)

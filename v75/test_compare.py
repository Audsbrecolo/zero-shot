"""Regression checks. Uses no Qwen, labels or production reports to simulate grouping."""

import copy, unittest
from measure import v7, compute
import fusion, glyphs, evaluate
import numpy as np
from consistency.objects import read_image
from consistency.glyph import canvas, ink


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = next(r for r in v7.samples() if r["file"] == "scifig125/022.png")
        cls.path = v7.image_path(v7.inputs(), cls.row)
        cls.doc = compute(cls.row, cls.path)
        cls.pools = [p for p in v7.source(cls.row)["pools"] if p["selected"]]

    def test_old_score(self):
        for g, p in zip(self.doc["groups"], self.pools):
            for x, y in zip(g["tests"], p["before"]["tests"]):
                if p["kind"] == "glyph":
                    self.assertAlmostEqual(x["metrics"]["pixel"], y["distance"], places=6)
                    self.assertAlmostEqual(
                        x["cf"]["excess"], x["cf"]["error"] - np.median(x["cf"]["ref_errors"])
                    )
                    self.assertTrue(all(0 <= v <= 1 for v in x["metrics"].values()))

    def test_target_excluded_from_fit(self):
        a = self.pools[0]["items"]
        gray = np.asarray(read_image(self.path).convert("L"))
        patches = np.stack([canvas(ink(gray, c), 16, 8) for c in a])
        fit = glyphs.fit("0", a, patches, 0)
        patches[0] = 0
        new = glyphs.fit("0", a, patches, 0)
        self.assertNotEqual(fit["error"], new["error"])
        for k in ["font", "size", "blur", "ref_fit", "ref_errors"]:
            self.assertEqual(fit[k], new[k])

    def test_features(self):
        a = np.zeros((20, 20), np.float32)
        a[3:17, 3:17] = 1
        a[6:14, 6:14] = 0
        b = a.copy()
        b[6:14, 6:14] = 1
        self.assertTrue(all(v == 0 for v in glyphs.features(a, a).values()))
        self.assertEqual(glyphs.features(a, b)["holes"], 1.0)
        self.assertEqual(glyphs.features(a, b)["components"], 0.0)

    def test_dependencies(self):
        d = copy.deepcopy(self.doc)
        old = fusion.fuse(d)
        extra = copy.deepcopy(d["groups"][0])
        extra["id"] = "X"
        d["groups"].append(extra)
        new = fusion.fuse(d)
        self.assertEqual(new["scores"]["v75_fused"], old["scores"]["v75_fused"])
        self.assertIn("duplicate", [r["type"] for r in new["relations"]])
        extra["role"] = "title"
        self.assertEqual(fusion.fuse(d)["evidence"][0]["weight"], 0)

    def test_missing(self):
        self.assertTrue(all(x is None for x in fusion.fuse(dict(groups=[]))["scores"].values()))
        no_glyph = dict(groups=[g for g in self.doc["groups"] if g["kind"] != "glyph"])
        r = fusion.fuse(no_glyph)
        self.assertIsNone(r["scores"]["v73_multi"])
        self.assertIsNotNone(r["scores"]["v75_fused"])

    def test_semantic(self):
        report = dict(version=v7.VERSION, sha256=self.row["sha256"], file=self.row["file"], checks=[])
        for p in self.pools:
            kept = p["pool"] == "G1"
            report["checks"].append(
                dict(
                    **p,
                    status="grouped" if kept else "no_match",
                    reason="test",
                    groups=[dict(ids=["C2", "C3", "C4", "C5"], role="y_tick")] if kept else [],
                    excluded=["C1"] if kept else [i["id"] for i in p["items"]]
                )
            )
        doc = compute(self.row, self.path, report)
        self.assertEqual(len(doc["groups"]), 1)
        self.assertEqual(len(doc["groups"][0]["tests"]), 4)
        self.assertAlmostEqual(doc["groups"][0]["tests"][1]["metrics"]["pixel"], 0.0269, places=4)
        report["checks"][0]["excluded"] = []
        with self.assertRaises(ValueError):
            compute(self.row, self.path, report)

    def test_metrics(self):
        rows = [dict(truth=t, x=0.5) for t in ("real", "ai_generated", "partial_ai")]
        r = evaluate.metrics(rows, "x")
        self.assertEqual(r["auroc"], 0.5)
        self.assertAlmostEqual(r["ap"], 2 / 3)
        self.assertEqual(r["fpr_at_80tpr"], 1.0)
        self.assertIsNone(evaluate.metrics(rows[:1], "x")["auroc"])
        self.assertEqual(evaluate.delta(rows, "x", "x")["delta_auc"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

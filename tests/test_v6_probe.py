import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

import v6_probe as cli
from science_image import dino_probe as p
from science_image.probe_metrics import ranking, paired_auc, operating_point


class ProbeTest(unittest.TestCase):
    def setUp(self):
        a = np.random.default_rng(5).integers(0, 256, (93, 151, 3), dtype=np.uint8)
        self.image = Image.fromarray(a)

    def test_haar_detail_conserves_low_pass(self):
        a = np.arange(8 * 12, dtype=np.float32).reshape(1, 8, 12, 1)
        h = p.haar_detail(a)
        self.assertEqual(h[0, 0, 0, 0], -19.5)
        np.testing.assert_allclose(h.reshape(2, 4, 3, 4).sum((1, 3)), 0)
        np.testing.assert_allclose(p.haar_detail(a - h), 0)

    def test_same_cosine_opposite_and_invalid(self):
        f = np.array([[1, 0], [0, 1], [3, 0], [0, -2]])
        np.testing.assert_array_equal(p.cosine_pairs(f), [1, -1])
        for bad in (f[:3], f * 0, [[np.nan], [1]]):
            with self.assertRaises(ValueError):
                p.cosine_pairs(bad)

    def test_spatial_order_and_reconstruction(self):
        x = p.patches(self.image, 4)
        y = np.concatenate([np.concatenate(row, axis=1) for row in np.split(x, 4)])
        np.testing.assert_array_equal(y, p.square(self.image, 896))

    def test_variant_independence(self):
        data = self.image.tobytes()
        for v in p.VARIANTS:
            x = p.degrade(self.image, v)
            self.assertEqual(x.mode, "RGB")
            self.assertEqual(x.size, (113, 70) if v == "resize75" else self.image.size)
        self.assertEqual(self.image.tobytes(), data)
        with self.assertRaises(ValueError):
            p.degrade(self.image, "unknown")

    def test_seed_batch_and_separate_channels(self):
        def encode(x):
            return x[:, ::32, ::32].reshape(len(x), -1)

        a = p.measure(self.image, encode, seed=77, batch_pairs=1)
        b = p.measure(self.image, encode, seed=77, batch_pairs=8)
        c = p.measure(self.image, encode, seed=78)
        self.assertEqual(a, b)
        self.assertEqual(a["warpad"], c["warpad"])
        self.assertNotEqual(a["rigid"], c["rigid"])
        self.assertEqual(len(a["patch_cosines"]), 4)
        self.assertAlmostEqual(a["warpad"], 1 - np.mean(a["patch_cosines"]))

    def test_no_artificial_signal_for_uniform_patches(self):
        def encode(x):
            return x[:, 0, 0]

        a = p.measure(Image.new("RGB", (2, 10), "white"), encode)
        self.assertAlmostEqual(a["warpad"], 0)
        self.assertGreater(a["rigid"], 0)

    def test_rank_ties_and_direction(self):
        y = [0, 0, 1, 1]
        self.assertEqual(ranking(y, [0, 1, 2, 3])["auroc"], 1)
        self.assertEqual(ranking(y, [3, 2, 1, 0])["auroc"], 0)
        self.assertEqual(ranking(y, [1] * 4)["ap"], 0.5)
        res = ranking(y, [0, 1, 1, 2])
        self.assertEqual(res["auroc"], 0.875)
        self.assertAlmostEqual(res["ap"], 0.5 + 1/3)
        self.assertIsNone(ranking([1], [0])["auroc"])
        with self.assertRaises(ValueError):
            ranking(y, [0, 1, 2, np.inf])
        self.assertEqual(operating_point(y, [0, 1, 1, 2], 1)["fpr"], 0.5)

    def test_cluster_bootstrap(self):
        rows = [dict(source_id=i, truth=t, rigid=j, warpad=-j)
                for i in range(3) for j, t in enumerate(("real", "partial_ai", "ai_generated"))]
        stats = paired_auc(rows, 25)
        self.assertEqual(stats["n_sources"], 3)
        self.assertEqual(stats["percentile_95"]["warpad_minus_rigid"], [-1, -1])
        with self.assertRaises(ValueError):
            paired_auc(rows[:-1])

    def test_input_hash_and_duplicate_guard(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            file = root / "a.png"
            self.image.save(file)
            sample = dict(image=file.name, id="a")
            cli.preflight(root, [sample])
            self.assertEqual(sample["sha256"], hashlib.sha256(file.read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                cli.preflight(root, [sample, dict(sample, id="b")])
            with self.assertRaises(ValueError):
                cli.preflight(root, [dict(sample, sha256="bad")])
            with self.assertRaises(ValueError):
                cli.image_bytes(root, dict(image="../a.png"))
            with zipfile.ZipFile(root / "test.zip", "w") as z:
                z.write(file, "a/a.png")
                self.assertEqual(cli.image_bytes(z, sample), file.read_bytes())
                z.write(file, "b/a.png")
                with self.assertRaises(ValueError):
                    cli.image_bytes(z, sample)

    def test_failed_vlm_rows_are_included(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "manifest.csv"
            path.write_text("image,status,truth\na.png,error,real\n", encoding="utf-8-sig")
            self.assertEqual(cli.manifest(path)[0]["truth"], "real")
            path.write_text("image,truth\nb.png,unknown\n")
            with self.assertRaises(ValueError):
                cli.manifest(path)

    def test_baseline_join_excludes_failed_runs(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "prior.csv"
            path.write_text("sha256,judge_eligible,status\na,0,ok\nb,,error\nc,2,ok\n")
            rows = [{"sha256": k} for k in "cab"]
            cli.attach_baseline(rows, path)
            self.assertEqual([r["v5c_eligible"] for r in rows], [1, 0, None])
            with self.assertRaises(ValueError):
                cli.attach_baseline(rows[1:], path)

    def test_alpha_on_white(self):
        import io
        buf = io.BytesIO()
        Image.new("RGBA", (3, 3), (0, 0, 0, 0)).save(buf, "PNG")
        self.assertEqual(cli.decode(buf.getvalue()).getpixel((0, 0)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()

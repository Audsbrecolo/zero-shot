"""Regression tests for truncated V7 responses. Uses no model weights."""
import json
import unittest
from types import SimpleNamespace
from PIL import Image
from science_image.decision import evidence_judge as j
from science_image.recovery import InvalidReply
from test_evidence_judge import answer


class RepairTest(unittest.TestCase):
    def setUp(self):
        image = Image.new("RGB", (90, 60), "white")
        self.views = SimpleNamespace(image=image, overview=image)
        self.areas = j.regions(image, {}, [], {})
        self.calls = []

    def request(self, stage, prompt, images, validate, **kwargs):
        self.calls.append(stage)
        if stage == "局部排序复核":
            return validate({"ids": ["C1","C4","C5","C2","C3","C6"]})
        template = json.loads(prompt.split("完整模板 ")[1].split("\n本次数据")[0])
        name = next(iter(template))
        keyset = [r["id"] for r in template[name]]
        source = dict(pairs=j.PROPOSE, checks=j.VERIFY, order=j.ORDER)[name]
        rows = answer(source, "tie_down")[name]
        if len(keyset) == 1:
            return validate({name: [r for r in rows if r["id"] == keyset[0]]})
        self.assertEqual(set(keyset), {r["id"] for r in rows})
        if name == "order":
            raise InvalidReply("missing ranks")
        return validate({name: rows[:1] if name == "pairs" else rows[:5]})

    def test_missing_rows_and_incomplete_order(self):
        detail = j.compare(self.views, self.areas, {}, self.request, True)
        self.assertEqual(detail["repaired"], ["R2", "R3", "C6", "order"])
        self.assertEqual(len(detail["pairs"]), 3)
        self.assertEqual(len(detail["checks"]), 6)
        self.assertEqual(len(detail["order"]), 6)
        self.assertEqual(sum(detail["rank_delta"].values()), -9)
        self.assertNotIn("局部竞争预测 补查 R1", self.calls)

    def test_discard_bad_batch_and_reread(self):
        def ask(stage, *args, **kwargs):
            if stage in ("局部竞争预测", "匿名逐项核验"):
                raise InvalidReply("invalid batch")
            return self.request(stage, *args, **kwargs)
        detail = j.compare(self.views, self.areas, {}, ask, False)
        self.assertEqual(len(detail["repaired"]), 9)
        self.assertEqual(len(detail["pairs"]), 3)
        self.assertEqual(len(detail["checks"]), 6)

    def test_wrong_single_id_cannot_fill_missing_row(self):
        def ask(stage, prompt, images, validate, **kwargs):
            return validate({"pairs": answer(j.PROPOSE,"up")["pairs"][:1]})
        with self.assertRaises(ValueError):
            j.compare(self.views, self.areas, {}, ask, False)

    def test_reject_duplicate_and_unknown_ids_or_label(self):
        valid = answer(j.PROPOSE, "up")["pairs"][0]
        for obj in [{"pairs":[valid,valid]}, {"pairs":[dict(valid,id="R9")]},
                    {"pairs":[valid], "label":"real"}, {"pairs":[dict(id="R1", **j.TEMPLATES["pairs"])]}]:
            def ask(stage, prompt, images, validate, **kwargs):
                return validate(obj)
            with self.assertRaises(ValueError):
                j.compare(self.views, self.areas, {}, ask, False)

    def test_errors_propagate(self):
        for error in [RuntimeError("GPU unavailable"), InvalidReply("no valid evidence")]:
            def fail(*args, **kwargs):
                raise error
            with self.assertRaises(type(error)):
                j.compare(self.views, self.areas, {}, fail, True)


if __name__ == "__main__":
    unittest.main()

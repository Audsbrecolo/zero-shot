"""No weights or dataset required. Exercise the real parser and decision rule."""
import unittest
from types import SimpleNamespace

from PIL import Image, ImageDraw

from science_image.decision import evidence_judge as j


def answer(prompt, mode):
    if prompt.startswith(j.PROPOSE):
        return dict(pairs=[dict(id=k, seen=k+"左边框有水平线", draft="两端线宽相同",
                                synthesis="相邻端点出现局部断裂", confound="压缩可改变边缘")
                           for k in ("R1", "R2", "R3")])
    if prompt.startswith(j.VERIFY):
        grades = {"up": [2,3,3,2,2,2], "down": [3,2,2,3,3,2], "mixed": [3,3,3,2,2,2],
                  "invisible": [0,3,3,0,0,0]}.get(mode, [2]*6)
        return dict(checks=[dict(id=f"C{i}", grade=g, detail="左侧端点与横线相交", limit="末端像素过少")
                            for i, g in enumerate(grades, 1)])
    if prompt.startswith(j.ORDER):
        seq = [1,4,5,3,2,6] if mode == "tie_down" else [6,3,2,1,4,5]
        return dict(order=[dict(id=f"C{i}", cell=i, reason=f"左侧第{i}处线段宽度可对照") for i in seq])
    raise AssertionError("Unexpected prompt " + prompt[:30])


def card(key, vote, group):
    return dict(role="notation", id=key, related_ids=[key], applicability="applicable",
                discrimination="weak", group=group, boxes_xyxy=[[1, 2, 10, 8]],
                weight=0.2, vote=vote, alternative_status="ruled_out",
                finding="左上角重复的图元", alternative="压缩导致边缘变化")


class Tests(unittest.TestCase):
    def run_case(self, mode, cards=None, conflict=()):
        im = Image.new("RGB", (130, 91), "white")
        ImageDraw.Draw(im).line((1, 3, 120, 90), fill="black")
        views = SimpleNamespace(image=im, overview=im, info={"file":"SECRET", "truth":"SECRET"})
        cards = cards or {}
        reviews = {k: dict(status="keep") for k in cards}

        def ask(stage, prompt, images, validate, **kw):
            self.assertEqual(kw["system_override"], j.SYSTEM)
            self.assertEqual(len(images), 4)
            self.assertNotIn("SECRET", prompt)
            if not prompt.startswith(j.PROPOSE):
                for word in ["draft", "synthesis", "ai_generated", "real"]:
                    self.assertNotIn(word, prompt)
            return validate(answer(prompt, mode))
        v, a = j.adjudicate(views, reviews, {"unresolved_conflicts":conflict}, ask, cards,
                            dict(blocking=list(conflict)))
        self.assertTrue(v["evidence_ids"])
        self.assertIn(v["label"], (j.REAL,j.AI))
        return v, a["evidence_judge"]

    def test_differential_both_ways(self):
        for mode, label in [("up",j.AI), ("down",j.REAL), ("mixed",j.AI)]:
            v, d = self.run_case(mode)
            self.assertEqual(v["label"], label)
            self.assertEqual(d["basis"], "crop_check")
            if mode == "mixed":
                self.assertEqual(d["counter_ids"], ["R2"])

    def test_equal_or_unreadable_no_default_class(self):
        for mode, label in [("tie_down",j.REAL), ("tie_up",j.AI), ("invisible",j.AI)]:
            v, d = self.run_case(mode)
            self.assertEqual(v["label"], label)
            self.assertEqual(d["confidence"], "low")
            self.assertEqual(d["basis"], "relative_rank")
            self.assertEqual(sum(d["review"]["delta"].values()), 0)
            self.assertEqual(abs(d["review_gap"]), 9)

    def test_duplicates_opposition_and_conflict(self):
        c = {i: card(i, j.REAL, "G1") for i in ["E1", "E2"]}
        v, d = self.run_case("up", c)
        self.assertEqual(d["groups"], ["E1"])
        self.assertEqual(v["label"], j.AI)
        c["E2"]["vote"] = j.AI
        self.assertEqual(self.run_case("up", c)[1]["groups"], [])
        c["E2"].update(group="G2", vote=j.REAL)
        v, d = self.run_case("up", c)
        self.assertEqual(d["basis"], "verified_groups")
        self.assertEqual(d["confidence"], "low")
        self.assertEqual(v["label"], j.REAL)
        self.assertFalse(self.run_case("up", c, [["E1","E2"]])[1]["groups"])

    def test_exclusions(self):
        for fields in (dict(status="drop"),dict(status="unsure"),dict(duplicate_of="E2"),
                       dict(issues=["location"]),dict(numeric_conflict=True),dict(supplement_unstable=True)):
            row = dict(status="keep")
            row.update(fields)
            clean, ids, _ = j.ledger({"E1":card("E1",j.AI,"G")},{"E1":row},{"unresolved_conflicts":[]})
            self.assertFalse(clean or ids)

    def test_forbidden_replies(self):
        valid = answer(j.VERIFY, "up")["checks"]
        for obj in [dict(label="real"),dict(label="uncertain", checks=valid),dict(checks=valid[1:]),
                    dict(checks=valid+[valid[0]]),dict(checks=[dict(valid[0],id="C9")]+valid[1:]),
                    *[dict(checks=[dict(valid[0],**f)]+valid[1:]) for f in
                      [dict(grade=True),dict(grade=4),dict(limit=""),dict(label="real"),dict(detail="real")]]]:
            with self.assertRaises(ValueError):
                j.parse(obj,"checks",[f"C{i}" for i in range(1,7)],("grade","detail","limit"))


if __name__ == "__main__":
    unittest.main()

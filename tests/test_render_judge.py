"""Exercise v3 end to end with scripted, label-free replies, including interruption."""

import tempfile
import csv
import sys
from contextlib import redirect_stdout
from io import StringIO
import batch_detect
from replay_render_tools import change
import unittest
from pathlib import Path
from unittest.mock import patch
from test_decision import Model, blind
from test_render_four import plan, checked, shapes
from test_render_instruments import controlled_render, empty_probe
from science_image import instruments
from science_image.checkpoints import Checkpoints
from science_image.decision import DecisionOptions
from science_image.decision.recheck import replication, retest, measurement_panel
from science_image.decision.render_judge import combine, validate, ablate
from science_image.evidence_log import records
from science_image.pipeline import run
from science_image.views import ImageViews


def preamble():
    return plan() + [
        blind("E1", "E2"),
        dict(reviews=[checked("E1", "repeat"), checked("E2", "edge", "drop")]),
        dict(focus="E1", real="字体重用", ai_generated="图元偏差", question="两处边角是否相同？"),
    ]


def answer(**changes):
    base = dict(
        label="ai_generated",
        evidence_ids=["E1"],
        counter_ids=[],
        comparability="valid",
        explanation="两处同类图元轮廓有差异",
        alternative_analysis="检查重采样和笔画",
        alternative_strength="weaker",
    )
    return {**base, **changes}


class ActiveJudge(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        path = self.root / "input.png"
        shapes().save(path)
        self.v = ImageViews(path, profile="paper")
        for target, value in (
            ("science_image.encoding.ocr_tool.extract", []),
            ("science_image.probes.preflight", empty_probe()),
            ("science_image.rendering.measure", controlled_render()),
            (
                "science_image.decision.render_judge.retest",
                {
                    "repeat": {"score": 0.21, "spatial": [{"score": 0.1}, {"score": 0.3}]},
                    "edge": {"score": 0.15},
                },
            ),
        ):
            ctx = patch(target, return_value=value)
            self.retest = ctx.start()
            self.addCleanup(ctx.stop)

    def ck(self):
        return Checkpoints(self.root, self.v.info["sha256"], {"policy": "render_four"})

    def pipeline(self, model):
        return run(
            self.v,
            model,
            checkpoint=self.ck(),
            policy="render_four",
            decision_options=DecisionOptions(),
            feedback_rounds=0,
            binary=True,
        )

    def test_new_judge_runs_with_one_group_and_resumes_reverse(self):
        with self.assertRaisesRegex(AssertionError, "Unexpected call"):
            self.pipeline(Model(preamble() + [answer()]))
        self.assertTrue((self.ck().path / "judge_recheck.json").is_file())
        model = Model([answer()])
        report = self.pipeline(model)
        self.assertEqual(self.retest.call_count, 1)
        self.assertEqual(len(model.log), 1)
        self.assertEqual(model.log[0][1], 2)
        audit = report["decision"]
        state = audit["adaptive"]
        self.assertEqual(audit["outcome"], "accepted")
        self.assertEqual(state["level"], "replicated_screen")
        self.assertEqual(state["fusion"]["score"], 0.1)
        self.assertEqual(state["eligible_ids"], ["E1"])
        self.assertEqual(state["context"][0]["id"], "E1")
        self.assertEqual(audit["reward"]["score"], 1)
        self.assertEqual(report["binary_comparison"]["basis"], "primary")
        events = list(records(report))
        self.assertEqual(sum(e["record_type"] == "agent" for e in events), 4)
        self.assertEqual(sum(e["record_type"] == "purification_round" for e in events), 1)
        self.assertEqual(
            next(e for e in events if e["record_type"] == "render_judge")["reward"], audit["reward"]
        )
        self.assertEqual(self.ck().completed()["verdict"], report["verdict"])

    def test_batch_default_and_proposal_export(self):
        out = self.root / "results"
        model = Model(preamble() + [answer(), answer()])
        argv = [
            "batch_detect.py",
            str(self.root),
            "--output-dir",
            str(out),
            "--decision",
            "enhanced",
            "--policy",
            "render_four",
            "--binary",
            "--feedback-rounds",
            "0",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(batch_detect, "LocalModel", return_value=model),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(batch_detect.main(), 0)
        with (out / "summary.csv").open(encoding="utf-8-sig") as f:
            row = next(csv.DictReader(f))
        self.assertEqual(row["render_judge"], "adaptive")
        self.assertEqual(row["judge_proposal"], row["label"])
        self.assertEqual(row["judge_level"], "replicated_screen")
        self.assertEqual(row["judge_eligible"], "1")
        self.assertEqual(row["image_sha256"], self.v.info["sha256"])
        self.assertNotIn('"direction":', model.log[-3][0])
        self.assertIn('"direction":', model.log[-1][0])

    def test_order_flip_abstains_and_preserves_binary(self):
        report = self.pipeline(Model(preamble() + [answer(), answer(label="uncertain", evidence_ids=[])]))
        self.assertEqual(report["verdict"]["label"], "uncertain")
        self.assertEqual(report["decision"]["adaptive"]["failed"], ["stable"])
        self.assertEqual(report["binary_comparison"]["basis"], "measurement_screen")

    def test_plausible_alternative_blocks_primary(self):
        report = self.pipeline(Model(preamble() + [answer(alternative_strength="comparable"), answer()]))
        self.assertIn("alternative_weaker", report["decision"]["reward"]["failed"])
        self.assertEqual(report["verdict"]["label"], "uncertain")

    def test_bad_references_and_format_do_not_become_source_evidence(self):
        report = self.pipeline(
            Model(preamble()[:-1] + [{}, {}, answer(evidence_ids=["X"]), answer(evidence_ids=["E2"])])
        )
        self.assertIn("plan_error", report["decision"]["adaptive"])
        self.assertEqual(report["decision"]["outcome"], "decision_format_error")
        self.assertTrue(report["format_degraded"])
        self.assertEqual(report["verdict"]["label"], "uncertain")
        self.assertEqual(report["binary_comparison"]["basis"], "measurement_screen")

    def test_retest_failure_keeps_agent_able_to_abstain(self):
        self.retest.return_value = {}
        report = self.pipeline(
            Model(preamble() + [answer(label="uncertain", evidence_ids=[], comparability="unclear")])
        )
        self.assertEqual(report["decision"]["adaptive"]["eligible_ids"], [])
        self.assertEqual(report["decision"]["outcome"], "agent_abstained")
        self.assertEqual(report["verdict"]["evidence_ids"], [])


class Safeguards(unittest.TestCase):
    def test_flip_counts_do_not_reward_abstention(self):
        self.assertEqual(change("real", "uncertain", "ai_generated"), "错误转弃判")
        self.assertEqual(change("real", "ai_generated", "ai_generated"), "纠正")
        self.assertEqual(change("real", "ai_generated", "real"), "改错")
        self.assertEqual(change("uncertain", "real", "real"), "补对")
        self.assertEqual(change("missing", "real", "real"), "缺结果")

    def test_negative_and_positive_assertions(self):
        item = dict(numeric=dict(all_pixels_equal=False, all_counts_equal_legend=False), finding="数值差异")
        for reason in [
            "灰度未逐像素全等",
            "灰度不完全一致",
            "灰度非逐像素全等",
            "未检出像素级全等",
            "图例颜色一致",
            "柱数与图例项数不匹配",
            "像素不全等",
            "灰度未达到像素级全等",
        ]:
            self.assertNotIn("numeric_conflict", instruments.reconcile(item, dict(reason=reason)), reason)
        for reason in ["两框灰度值完全一致", "柱数与图例项数一致", "灰度不全等，但逐像素一致"]:
            self.assertTrue(instruments.reconcile(item, dict(reason=reason))["numeric_conflict"])

    def test_real_direction_needs_counter_and_no_double_count(self):
        rows = {
            "R": dict(eligible=True, group="one", direction="real", weight=-0.3),
            "E": dict(eligible=False, group="one", direction="ai_generated", weight=0),
        }
        response = answer(label="real", evidence_ids=["R"])
        with self.assertRaises(ValueError):
            validate(response, rows)
        self.assertEqual(validate(dict(response, counter_ids=["E"]), rows)["label"], "real")
        rows["copy"] = dict(rows["R"])
        self.assertEqual(len(combine(rows)["groups"]), 1)
        with self.assertRaises(ValueError):
            validate(dict(response, evidence_ids=["R", "copy"], counter_ids=["E"]), rows)
        rows["B"] = dict(eligible=True, group="two", direction="ai_generated", weight=0.2)
        self.assertEqual(ablate(rows, True)["one"], "ai_generated")
        rows["B"]["group"] = "one"
        self.assertEqual(combine(rows)["disputed"], ["one"])
        self.assertEqual(combine(rows)["label"], "uncertain")

    def test_real_recheck_and_minimum_support(self):
        render = controlled_render()
        data = retest(shapes(), render, [dict(check=dict(kind=k)) for k in ("repeat", "edge", "bar_count")])
        self.assertIn("spatial", data["repeat"])
        self.assertEqual(data["edge"]["scale"], 0.85)
        check = dict(score=-0.15, kind="repeat")
        for holdouts, expected in [
            ([-0.2, -0.1], -0.1),
            ([-0.1], None),
            ([-0.2, 0.1], None),
            ([-0.2, 0], None),
        ]:
            self.assertEqual(
                replication(check, dict(score=-0.3, spatial=[dict(score=x) for x in holdouts])), expected
            )
        count = dict(kind="bar_count", score=0.8, counts=[3, 4], legend=4)
        self.assertIsNone(replication(count, dict(status="review", counts=[4, 4], legend=4)))

    def test_global_measurement_survives_local_drop_but_not_refutation(self):
        records = [
            dict(id="A", group="X", origin="O", check=dict(kind="repeat", score=-0.3), reason="excluded")
        ]
        reviews = {"A": dict(status="drop", issues=[])}
        log = dict(history={"A": [dict(after_graph={}, review=dict(tool="na"))]})
        self.assertEqual(measurement_panel(records, reviews, log)["score"], -0.3)
        log["history"]["A"][0]["after_graph"]["refuted"] = True
        self.assertIsNone(measurement_panel(records, reviews, log)["score"])


if __name__ == "__main__":
    unittest.main()

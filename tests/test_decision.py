"""Enhanced judge contract and integration tests. Scripted outputs, no model download."""

import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

import detect
from science_image.decision import DecisionOptions, add_arguments, from_args
from science_image.decision.evidence_fusion import components
from science_image.pipeline import run
from science_image.views import ImageViews
from score_images import score

AI = "ai_generated"
PART = "partial_ai"
SMALL = DecisionOptions(hypothesis_reasoning=False, counterfactual=False, stability_check=False)


class Model:
    backend = model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.log = []

    def ask(self, system, prompt, images):
        self.log.append((prompt, len(images)))
        if not self.replies:
            raise AssertionError("Unexpected call " + prompt[:45])
        return json.dumps(self.replies.pop(0))


def observation(n, region="TL"):
    return dict(
        region=region, location=f"区域{n}", finding=f"唯一线索{n}", direction=AI, alternative="人工排版"
    )


def page(*rows):
    return dict(checked="已检查", observations=rows)


def blind(*keys):
    return dict(readings=[dict(id=i, reading="读取结果", visible=True) for i in keys])


def row(key, direction=AI, links=None, status="keep"):
    return dict(
        id=key,
        direction=direction,
        reason="已对照",
        visual="agree",
        status=status,
        tool="na",
        alternative_status="ruled_out",
        source_ids=[],
        relations=links or {},
    )


def evidence(*rows, observations=None):
    observations = observations or [observation(n + 1) for n in range(len(rows))]
    replies = [page(*observations), page(), page(), page()]
    if rows:
        replies += [blind(*(r["id"] for r in rows)), dict(reviews=rows)]
    return replies


def assess(key, disc="strong", scope="global", app="applicable"):
    return dict(id=key, discrimination=disc, scope=scope, applicability=app, limitations="核对单位与分组")


def audit(*rows):
    return dict(assessments=rows)


def verdict(*ids, label=AI, counters=()):
    return dict(
        label=label,
        evidence_ids=ids,
        counter_ids=counters,
        explanation="可视核查",
        alternative_analysis="排除双轴",
    )


def argument(name, *ids):
    return dict(support=ids, against=[], unexplained=[], verification="无", summary=name)


class DecisionTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.path = self.root / "input.png"
        Image.new("RGB", (120, 90), "white").save(self.path)
        self.views = ImageViews(self.path, profile="paper")

    def judge(self, replies, options=SMALL, **args):
        self.model = Model(replies)
        result = run(self.views, self.model, feedback_rounds=0, decision_options=options, **args)
        self.assertEqual(self.model.replies, [])
        self.assertEqual(result["calls"], len(self.model.log))
        json.dumps(result, allow_nan=False)
        return result

    def test_full_aegis_and_binary_preserve_separate_labels(self):
        choice = verdict("E1", label=PART)
        result = self.judge(
            [
                *evidence(row("E1")),
                audit(assess("E1", scope="local")),
                argument("real-private"),
                argument("global-private"),
                argument("local-private", "E1"),
                choice,
                choice,
                choice,
            ],
            DecisionOptions(scope="aegis"),
            binary=True,
        )
        log = result["decision"]
        self.assertEqual(result["verdict"]["label"], PART)
        self.assertEqual(result["binary_comparison"]["label"], AI)
        self.assertEqual(log["reward"]["score"], 1)
        self.assertTrue(log["counterfactual"]["sensitive"])
        self.assertNotIn("real-private", self.model.log[8][0])
        self.assertNotIn("global-private", self.model.log[9][0])
        self.assertEqual(self.model.log[-2][1], 0)
        self.assertNotIn("local-private", self.model.log[-2][0])
        self.assertTrue(
            self.model.log[-1][0].index("local-private") < self.model.log[-1][0].index("real-private")
        )
        self.assertNotIn("whitespace", self.views.info)

    def test_unknown_scope_or_unlocalized_local_cannot_establish_aegis_label(self):
        for scope in ("local", "unknown"):
            result = self.judge(
                [
                    *evidence(row("E1"), observations=[observation(1, "ALL")]),
                    audit(assess("E1", scope=scope)),
                ],
                replace(SMALL, scope="aegis"),
            )
            self.assertEqual(result["decision"]["outcome"], "no_support")

    def test_invalid_citation_and_missing_audit_id_fail_closed(self):
        for tail in (
            [audit(assess("E9"))] * 2,
            [audit(assess("E1")), verdict("E9"), verdict("E9")],
            [audit(assess("E1")), verdict("E1", label=PART), verdict("E1", label=PART)],
        ):
            with self.assertRaisesRegex(ValueError, "连续两次"):
                self.judge([*evidence(row("E1")), *tail])

    def test_excluded_and_neutral_not_votes(self):
        result = self.judge(
            [
                *evidence(row("E1"), row("E2", "neutral"), row("E3", status="drop")),
                audit(assess("E1", app="unusable"), assess("E2")),
                dict(label="real", explanation="补充"),
            ],
            binary=True,
        )
        self.assertEqual(result["decision"]["eligible_ids"], ["E2"])
        self.assertEqual(result["verdict"]["label"], "uncertain")
        self.assertNotIn("唯一线索1", self.model.log[-1][0])
        self.assertNotIn("唯一线索3", self.model.log[-1][0])

    def test_no_evidence_and_trace_only(self):
        self.assertEqual(self.judge(evidence())["decision"]["outcome"], "no_support")
        ae = Mock()
        ae.measure.return_value = dict(measured_size=[120, 90], min_error=0.01, models=[dict(error=0.01)])
        result = self.judge([*evidence(), dict(reviews=[row("T_AE")])], aeroblade=ae)
        self.assertEqual(result["decision"]["assessments"]["T_AE"]["weight"], 0)
        self.assertEqual(result["verdict"]["label"], "uncertain")

    def test_opposite_interpretations_not_factual_conflict(self):
        out = self.judge(
            [
                *evidence(row("E1"), row("E2", "real"), observations=[observation(1)] * 2),
                audit(assess("E1"), assess("E2")),
            ]
        )
        self.assertFalse(out["purification"]["unresolved_conflicts"])
        self.assertIn("interpretation", [e["kind"] for e in out["purification"]["relations"]])
        self.assertEqual(out["decision"]["fusion"]["disputed"], ["G_E1"])
        self.assertEqual(out["verdict"]["label"], "uncertain")

    def test_two_weak_dependent_observations_are_one(self):
        first = evidence(row("E1", links={"E2": "dependency"}), row("E2"))
        app = audit(assess("E1", "weak"), assess("E2", "weak"))
        result = self.judge([*first, app, verdict("E1", "E2"), verdict("E1")])
        self.assertEqual(result["verdict"]["label"], "uncertain")
        self.assertEqual(
            result["decision"]["fusion"]["support"][AI], round(result["reviews"][0]["reward"] * 0.5, 4)
        )

    def test_independent_weak_evidence_and_ablation(self):
        for fusion in (True, False):
            result = self.judge(
                [
                    *evidence(row("E1", links={"E2": "support"}), row("E2")),
                    audit(assess("E1", "weak"), assess("E2", "weak")),
                    verdict("E1", "E2"),
                ],
                replace(SMALL, evidence_fusion=fusion),
            )
            self.assertEqual(result["verdict"]["label"], AI)
            self.assertEqual('"weight"' in self.model.log[-1][0], fusion)

    def test_shared_reading_from_prior_round_still_groups(self):
        def event(*refs):
            return dict(review=dict(source_ids=refs))

        links = components(
            dict(
                relations=[dict(left="a", right="c", kind="dependency")],
                history={"a": [event("same"), event("other")], "b": [event("same")], "c": [event()]},
            )
        )
        self.assertEqual(set(links["b"]), {"a", "b", "c"})

    def test_critical_returns_to_original_role_exactly_once(self):
        first = evidence(row("E1", links={"E2": "conflict"}), row("E2"))
        result = self.judge(
            [
                *first,
                blind("E1", "E2"),
                dict(reviews=[row("E1"), row("E2", status="drop")]),
                audit(assess("E1")),
                verdict("E1"),
            ]
        )
        self.assertEqual(result["verdict"]["label"], AI)
        self.assertEqual([r["round"] for r in result["purification"]["rounds"]], [0, 3])
        self.assertIn("裁决定向复查 encoding.1", result["attempts"])
        self.assertNotIn("唯一线索1", self.model.log[6][0])
        self.assertFalse(result["decision"]["blocking"])
        unresolved = self.judge([*first, blind("E1", "E2"), dict(reviews=[row("E1"), row("E2")])])
        self.assertEqual(unresolved["decision"]["outcome"], "critical_conflict")

    def test_zero_round_limit(self):
        result = self.judge(
            evidence(row("E1", links={"E2": "conflict"}), row("E2")), replace(SMALL, rounds=0)
        )
        self.assertEqual(result["decision"]["blocking"], [["E1", "E2"]])
        self.assertFalse(result["decision"]["conflicts"][0]["rechecked"])

    def test_peripheral_conflict_quarantined_only_with_independent_witness(self):
        for usable in (True, False):
            first = evidence(row("E1", links={"E2": "conflict"}), row("E2"), row("E3"))
            result = self.judge(
                [
                    *first,
                    dict(
                        conflicts=[dict(id="C1", impact="peripheral", independent_id="E3", reason="其他面板")]
                    ),
                    audit(assess("E3", app="applicable" if usable else "unusable")),
                    *([verdict("E3")] if usable else []),
                ]
            )
            self.assertEqual(result["verdict"]["label"], AI if usable else "uncertain")
            if usable:
                self.assertNotIn("唯一线索1", self.model.log[-1][0])
                self.assertNotIn("唯一线索2", self.model.log[-1][0])

    def test_counterfactual_subsets_have_no_image_or_hypothesis_leakage(self):
        replies = [
            *evidence(row("E1"), row("E2"), row("E3", "neutral")),
            audit(assess("E1"), assess("E2"), assess("E3")),
            verdict("E1"),
            verdict("E1"),
            verdict("E1"),
            verdict("E2"),
            verdict("E1"),
        ]
        result = self.judge(replies, replace(SMALL, counterfactual=True))
        self.assertEqual(result["verdict"]["label"], AI)
        self.assertFalse(result["decision"]["counterfactual"]["sensitive"])
        for _, n in self.model.log[-4:]:
            self.assertEqual(n, 0)
        self.assertNotIn("唯一线索1", self.model.log[-2][0])
        self.assertNotIn("唯一线索2", self.model.log[-3][0])
        self.assertNotIn("唯一线索3", self.model.log[-1][0])

    def test_order_instability_rejected_only_if_reward_enabled(self):
        replies = [
            *evidence(row("E1"), row("E2")),
            audit(assess("E1"), assess("E2")),
            verdict("E1"),
            verdict(label="uncertain"),
        ]
        for reward in (True, False):
            result = self.judge(replies, replace(SMALL, stability_check=True, decision_reward=reward))
            self.assertEqual(result["verdict"]["label"], "uncertain" if reward else AI)
            self.assertFalse(result["decision"]["stability"]["order_stable"])

    def test_stronger_unanswered_opposition_is_not_ignored(self):
        result = self.judge(
            [
                *evidence(row("E1"), row("E2", "real"), row("E3", "real")),
                audit(assess("E1"), assess("E2"), assess("E3")),
                verdict("E1"),
            ]
        )
        self.assertEqual(result["decision"]["reward"]["failed"], ["conflict", "weighted_support"])
        self.assertEqual(result["verdict"]["label"], "uncertain")

    def test_cli_presets_and_validation(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser)
        parser.set_defaults(mode="agents", profile="paper", trace_only=False)

        def parse(*args):
            return from_args(parser.parse_args(args))

        self.assertIsNone(parse())
        self.assertEqual(parse("--decision", "enhanced"), DecisionOptions())
        self.assertTrue(parse("--counterfactual").counterfactual)
        self.assertFalse(parse("--counterfactual").hypothesis_reasoning)
        self.assertFalse(parse("--decision", "enhanced", "--no-decision-reward").decision_reward)
        for flags in (
            ["--decision", "baseline", "--evidence-fusion"],
            ["--decision", "enhanced", "--trace-only"],
            ["--decision", "enhanced", "--mode", "direct"],
            ["--decision-rounds", "1", "--no-conflict-resolution"],
        ):
            with (
                patch.object(sys, "argv", ["detect.py", str(self.path), *flags]),
                patch.object(detect, "LocalModel") as load,
            ):
                with redirect_stderr(io.StringIO()):
                    self.assertNotEqual(detect.main(), 0)
                load.assert_not_called()

    def test_cli_enables_purification_and_saves_result(self):
        out = self.root / "out.json"
        model = Model([*evidence(row("E1")), audit(assess("E1")), verdict("E1")])
        with (
            patch.object(sys, "argv", ["detect.py", str(self.path), "--evidence-fusion", "--out", str(out)]),
            patch.object(detect, "LocalModel", return_value=model),
        ):
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                self.assertEqual(detect.main(), 0)
        result = json.loads(out.read_text())
        self.assertIn("purification", result)
        self.assertTrue(result["decision"]["settings"]["evidence_fusion"])
        self.assertEqual(result["verdict"]["label"], AI)

    def test_scope_scoring_abstentions_and_settings(self):
        manifest = self.root / "set.csv"
        lines = ["image,label,report,source"]
        for i, (target, pred) in enumerate([("real", "real"), (AI, "uncertain"), (PART, PART)]):
            path = self.root / f"{i}.png"
            Image.new("RGB", (100, 80 + i), "white").save(path)
            view = ImageViews(path, profile="paper")
            report = dict(
                image=view.info,
                backend="fake",
                model="test",
                mode="agents",
                decision=dict(settings=dict(scope="aegis")),
                calls=4 + i,
                verdict=dict(label=pred),
                binary_comparison=dict(label="real" if not i else AI),
            )
            detect.save_report(report, self.root / f"{i}.json")
            lines.append(f"{i}.png,{target},{i}.json,fixture")
        manifest.write_text("\n".join(lines))
        result = score(manifest)["overall"]
        self.assertEqual(result["average_calls"], 5)
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)
        self.assertEqual(result["accuracy_decided"], 1)
        self.assertAlmostEqual(result["balanced_accuracy"], 2 / 3)
        self.assertEqual(score(manifest, binary=True)["overall"]["accuracy_all"], 1)
        report["decision"]["settings"]["scope"] = "binary"
        detect.save_report(report, self.root / "2.json")
        with self.assertRaisesRegex(ValueError, "分开统计"):
            score(manifest)

    def test_removal_drops_all_dependencies_and_unrelated_review_text(self):
        first = row("E1", links={"E2": "dependency"})
        first["reason"] = "参照另一条唯一线索3"
        result = self.judge(
            [
                *evidence(first, row("E2"), row("E3")),
                audit(assess("E1"), assess("E2"), assess("E3")),
                verdict("E1"),
                verdict("E1"),
                verdict("E1"),
                verdict("E3"),
            ],
            replace(SMALL, counterfactual=True),
        )
        tests = result["decision"]["counterfactual"]["tests"]
        self.assertEqual(tests["only_cited"]["ids"], ["E1", "E2"])
        self.assertEqual(tests["without_cited"]["ids"], ["E3"])
        self.assertNotIn("唯一线索3", self.model.log[-2][0])
        self.assertNotIn("唯一线索2", self.model.log[-1][0])
        self.assertNotIn("唯一线索1", self.model.log[-1][0])

    def test_cited_only_failure_preserves_initial_and_abstains(self):
        result = self.judge(
            [
                *evidence(row("E1"), row("E2")),
                audit(assess("E1"), assess("E2")),
                verdict("E1"),
                verdict("E1"),
                verdict(label="uncertain"),
                verdict("E2"),
            ],
            replace(SMALL, counterfactual=True),
        )
        self.assertEqual(result["decision"]["initial"]["label"], AI)
        self.assertEqual(result["decision"]["reward"]["failed"], ["faithfulness"])
        self.assertEqual(result["verdict"]["label"], "uncertain")

    def test_reversed_and_filtered_stability_are_separate(self):
        result = self.judge(
            [
                *evidence(row("E1"), row("E2")),
                audit(assess("E1"), assess("E2", "weak")),
                verdict("E1"),
                verdict("E1"),
                verdict("E1"),
            ],
            replace(SMALL, stability_check=True),
        )
        records = self.model.log[-2][0]
        self.assertLess(records.index("唯一线索2"), records.index("唯一线索1"))
        self.assertNotIn("唯一线索2", self.model.log[-1][0])
        self.assertFalse(result["decision"]["stability"]["weak_removal"]["changed"])

    def test_same_source_cannot_certify_peripheral_conflict(self):
        result = self.judge(
            [
                *evidence(row("E1", links={"E2": "conflict", "E3": "dependency"}), row("E2"), row("E3")),
                dict(conflicts=[dict(id="C1", impact="peripheral", independent_id="E3", reason="其他面板")]),
                audit(assess("E3")),
            ],
            replace(SMALL, rounds=0),
        )
        self.assertEqual(result["decision"]["conflicts"][0]["impact"], "critical")
        self.assertEqual(result["decision"]["outcome"], "critical_conflict")

    def test_invalid_hypothesis_and_false_counter_ids(self):
        first = [*evidence(row("E1")), audit(assess("E1"))]
        with self.assertRaisesRegex(ValueError, "独立假设"):
            self.judge(first + [argument("bad", "E1")] * 2, DecisionOptions())
        with self.assertRaisesRegex(ValueError, "反证"):
            self.judge(
                [
                    *evidence(row("E1"), row("E2")),
                    audit(assess("E1"), assess("E2")),
                    *[verdict("E1", counters=["E2"])] * 2,
                ]
            )

"""Training-free control cases and interruption tests. No labels reach the model."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from replay_purification import compare
from science_image import policy
from science_image.checkpoints import Checkpoints
from science_image.pipeline import run
from science_image.purification import grounding
from science_image.views import ImageViews
from score_images import evidence_metrics, score
from test_decision import SMALL, Model, assess, audit, blind, observation, page, row, verdict


class GroundedTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.path = self.root / "ai_generated.png"
        Image.new("RGB", (400, 300), "white").save(self.path)
        self.views = ImageViews(self.path, profile="paper")
        self.route = dict(kinds=["chart"], reason="坐标图")
        self.item = dict(observation(1), original_size=[400, 300], boxes_xyxy=[[0, 0, 200, 150]],
                         role="encoding", id="E1", anchor="Control")
        self.read = dict(visible=True, reading="Control")
        self.ref = dict(row("E1"), basis="artifact")

    def test_human_audit_metrics_do_not_count_unsure_as_dropped(self):
        path = self.root / "human.csv"
        path.write_text("report_sha256,id,annotation\na,E1,false\na,E2,false\na,E3,useful\n")
        results = {("a", "E1"): "drop", ("a", "E2"): "unsure", ("a", "E3"): "keep"}
        stats = evidence_metrics(path, results)
        self.assertEqual(stats["false_drop_rate"], .5)
        self.assertEqual(stats["false_quarantine_rate"], .5)
        self.assertEqual(stats["useful_retention"], 1)
        self.assertEqual(stats["hallucination_kept"], 0)
        with self.assertRaises(ValueError):
            evidence_metrics(path, {})

    def test_glyph_leads_use_both_pixels_and_shared_tool_cannot_vote_twice(self):
        from science_image.decision.evidence_fusion import components
        from science_image.purification.evidence_schema import boxes_for, crop_sheet
        pair = dict(first=dict(box=[12, 20, 25, 37]), second=dict(box=[108, 26, 119, 39]),
                    char="A", contour_changed=True, ssim=0.4)
        data = dict(glyph=dict(comparisons=[pair]), regions=[{}, {}])
        lead, = policy.measurement_leads("notation", data, self.views.image.size)
        self.assertEqual(lead["direction"], "neutral")
        self.assertEqual(lead["origin_fact"], "notation.0.glyph.3")
        self.assertEqual(boxes_for(lead, self.views), [[12,20,25,37], [108,26,119,39]])
        self.assertGreater(crop_sheet([dict(lead, id="E1")], self.views, 0, compact=True).height, 50)
        origin = lead["origin_fact"]
        groups = components(dict(history={
            "E1":[dict(review=dict(source_ids=[]), assessment=dict(origin_fact=origin))],
            "E2":[dict(review=dict(source_ids=[origin]))]}, relations=[]))
        self.assertEqual(groups["E1"], ["E1", "E2"])

    def test_routing_union_fallback_and_adapter_guard(self):
        self.assertEqual(policy.route(self.route)["roles"], ["encoding", "notation"])
        self.assertEqual(policy.route(dict(kinds=["diagram", "panels"], reason="mixed"))["roles"],
                         ["connections", "notation", "panels"])
        for bad in (None, {}, dict(kinds=["fake"], reason="x"), dict(kinds=["unknown"], reason="x")):
            self.assertEqual(policy.route(bad)["roles"], list(policy.PAPER_ROLES))
        model = Model([])
        model.panels_lora = "adapter"
        with self.assertRaises(ValueError):
            run(self.views, model, policy="adaptive", decision_options=SMALL)

    def test_ocr_controls_same_token_repeated_and_missing(self):
        inside = dict(text="Control", box=[30, 30, 90, 60], confidence=0.98)
        outside = dict(inside, box=[240, 200, 320, 240])
        for words, expected in (([outside], "outside_only"), ([inside], "overlap"),
                                ([inside, outside], "overlap"), ([dict(outside, confidence=.4)], None),
                                ([], None)):
            p = grounding.location_check(self.item, {"encoding": {"ocr": words}})
            self.assertEqual(p.get("Control", {}).get("status"), expected)
            _, d = grounding.evaluate(dict(self.item, box1000=[0, 0, 500, 500]), self.read,
                                      self.ref, [], {}, p)
            if expected == "outside_only":
                self.assertEqual(d["status"], "unsure")
                self.assertIn("location", d["issues"])
                self.assertEqual(d["reward"], 0)
            else:
                self.assertNotIn("location", d["issues"])
        quoted = dict(self.item, finding="局部有 'Control'。")
        del quoted["anchor"]
        self.assertTrue(grounding.location_check(quoted, {"text_edge_measurement": {"words": [outside]}}))

    def test_no_reward_from_self_agreement_or_ordinary_appearance(self):
        for basis in ("ordinary", "unknown", "provenance"):
            raw = dict(self.ref, direction="real", basis=basis, alternative_status="na")
            v, d = grounding.evaluate(self.item, self.read, raw, [], {}, {})
            self.assertEqual(raw["direction"], "real")
            self.assertEqual(v["direction"], "neutral")
            self.assertLess(d["reliability"], 0.75)
            self.assertEqual(d["reward"], 0)
        _, d = grounding.evaluate(self.item, self.read, self.ref, [], {}, {})
        self.assertEqual(d["status"], "unsure")
        self.assertIn("localize", d["issues"])

    def test_measured_lead_keeps_provenance_separate_and_requires_real_reference(self):
        check = dict(id="bar", status="check_again", mark_box=[40, 60, 80, 110],
                     label_box=[40, 40, 80, 55], printed=6, measured=4, delta=2, tolerance=.1,
                     alternative="误差线")
        lead, = policy.measurement_leads("encoding", dict(consistency=dict(checks=[check])), (400, 300))
        self.assertEqual(lead["direction"], "neutral")
        source = lead["origin_fact"]
        facts = {source: dict(value=check, role="encoding", size=[400, 300], reliable=True)}
        proposal = dict(self.ref, tool="supports", source_ids=[source])
        _, d = grounding.evaluate(dict(self.item, **lead), self.read, proposal, [], facts, {})
        self.assertEqual(d["matched_sources"], [source])
        self.assertEqual(d["reward"], d["reliability"] * d["discrimination"])
        self.assertGreater(d["reward"], 0)
        facts[source]["reliable"] = False
        _, d = grounding.evaluate(dict(self.item, **lead), self.read, proposal, [], facts, {})
        self.assertEqual(d["reward"], 0)
        self.assertIn("tool", d["issues"])

    def test_independent_positive_controls_both_directions_and_graph(self):
        for label, basis in (("real", "provenance"), ("ai_generated", "artifact")):
            x = dict(observation(1), box1000=[10, 10, 200, 250], direction=label)
            y = dict(observation(2), box1000=[300, 310, 450, 470], direction=label)
            ids = ["E1", "E2"]
            replies = [self.route, page(x, y), page(), blind(*ids),
                       dict(reviews=[dict(row(k, label), basis=basis) for k in ids]),
                       audit(*[assess(k) for k in ids]), verdict(*ids, label=label)]
            model = Model(replies)
            report = run(self.views, model, decision_options=SMALL, policy="adaptive")
            self.assertEqual(report["verdict"]["label"], label)
            self.assertEqual(report["decision"]["fusion"]["support"][label], .75)
            self.assertEqual(report["reviews"][0]["reward"], .375)
            self.assertTrue(all(self.path.name not in p for p, n in model.log))
            self.assertEqual(model.log[3][1], 1)
            self.assertNotIn(x["finding"], model.log[3][0])
            self.assertEqual(report["inspections"]["panels"]["status"], "skipped")
        d = dict(status="drop", reward=1, discrimination=1)
        grounding.finalize({"x": d})
        self.assertEqual(d["reward"], 0)

    def test_checkpoint_resume_location_conflict_and_early_stop(self):
        from zipfile import ZipFile
        def checkpoint():
            return Checkpoints(self.root, self.views.info["sha256"], dict(policy="adaptive"))
        edge = dict(status="ok", threshold_px=5., edges=[],
                    words=[dict(text="Control", box=[310, 210, 380, 230], confidence=.96)])
        x = dict(observation(1), anchor="Control", box1000=[0, 0, 500, 500])
        start = [self.route, page(x), page(), blind("E1"), dict(reviews=[self.ref])]
        cp = checkpoint()
        with patch("science_image.pipeline.measure_text_edges", return_value=edge):
            with self.assertRaisesRegex(AssertionError, "Unexpected call"):
                run(self.views, Model(start), decision_options=SMALL, policy="adaptive", checkpoint=cp)
        first = json.loads((cp.path / "purification_round_0.json").read_text())
        self.assertEqual(first["rewards"], {"E1": 0.0})
        self.assertIn("location", first["decisions"]["E1"]["issues"])
        resumed = Model([blind("E1"), dict(reviews=[self.ref])])
        result = run(self.views, resumed, decision_options=SMALL, policy="adaptive", checkpoint=checkpoint())
        self.assertEqual(len(resumed.log), 2)
        self.assertEqual(result["reviews"][0]["status"], "unsure")
        self.assertEqual(result["verdict"]["label"], "uncertain")
        self.assertEqual(result["purification"]["rounds"][-1]["stopped"], {"E1": "no_new_information"})
        self.assertEqual(result["purification"]["unresolved_ids"], ["E1"])
        self.assertFalse((cp.path / "purification_round_2.json").exists())
        self.assertEqual(checkpoint().completed()["verdict"], result["verdict"])
        archived = self.root / "audit.zip"
        with ZipFile(archived, "w") as z:
            for p in cp.path.glob("*.json"):
                z.write(p, f"image.json.checkpoints/{cp.path.name}/{p.name}")
        self.assertEqual(compare([archived])["counts"]["replay_outside_flags"], 1)
        with self.assertRaisesRegex(ValueError, "Duplicate image"):
            compare([archived, archived])

    def test_adaptive_scoring_allows_different_routes_under_one_configuration(self):
        manifest = self.root / "manifest.csv"
        lines = ["image,label,report,source"]
        for kind, role, color in [("chart", "encoding", "white"), ("diagram", "connections", "blue")]:
            image = self.root / (kind + ".png")
            Image.new("RGB", (140, 100), color).save(image)
            result = run(ImageViews(image, profile="paper"),
                         Model([dict(kinds=[kind], reason=kind), page(), page()]),
                         policy="adaptive", decision_options=SMALL)
            result["purification"]["settings"]["requested_tools"] = dict(encoding=True, connections=True)
            result["image"][role] = dict(adapter=None)
            (self.root / (kind + ".json")).write_text(json.dumps(result))
            lines.append(f"{image.name},real,{kind}.json,test")
        manifest.write_text("\n".join(lines))
        self.assertEqual(score(manifest)["overall"]["n"], 2)

"""Blind readings, tool-grounded review and bounded feedback for paper evidence."""

from collections import defaultdict
from copy import deepcopy

from ..evidence import batches, pack
from . import evidence_graph, feedback_controller, grounding, reliability_tool
from .alternative_tool import CHECKS, verification_prompt
from .evidence_schema import boxes_for, crop_sheet, verification
from .verification_tool import blind_read, lookup, measure_role


def purify(views, candidates, ask, review, rounds, *, resolver=None, checkpoint=None, grounded=False, progress=lambda message: None):
    four = "rendering" in views.info
    if four:
        from ..render_four import VERIFY
    items = [dict(e, boxes_xyxy=boxes_for(e, views), original_size=views.image.size) for e in candidates]
    history = {e["id"]: [] for e in items}
    records, latest, edges, decisions = {}, {}, set(), {}
    active, events, feedback = [], [], {}
    pending = items
    positions = {e["id"]: grounding.location_check(e, views.info) for e in items} if grounded else {}
    # Round 3 is reserved for one targeted read, even when ordinary feedback is disabled.
    for turn in [*range(rounds + 1), *([3] if resolver else [])]:
        name = f"purification_round_{turn}"
        saved = checkpoint.restore(name) if checkpoint else None
        if saved:
            progress(f"恢复自净化第 {turn} 轮")
            for key, entry in saved["history"].items():
                history[key].append(entry)
                latest[key] = entry["assessment"]
            for record in saved["measurements"]:
                records[record["role"], turn] = record
            decisions = saved["decisions"]
            edges = {tuple(edge) for edge in saved["edges"]}
            events.append(saved["event"])
            active = events[-1]["conflicts"]
            feedback = saved["feedback"]
            pending = [e for e in items if e["id"] in feedback]
            if resolver:
                resolver.cases = saved["cases"]
            continue
        if turn == 3:
            if not active:
                break
            targets = resolver.route(views, items, decisions, edges, active, ask)
            pending = [e for e in items if e["id"] in targets]
        if not pending:
            break
        groups = defaultdict(list)
        for e in pending:
            groups[e["role"]].append(e)
        reads = {}
        for role, group in groups.items():
            parts = list(batches(group))
            if grounded:
                # Never show an overview alongside a blind local read.
                full = [[0, 0, *views.image.size]]
                parts = [part for whole in (False, True)
                         for part in batches([e for e in group if (e["boxes_xyxy"] == full) == whole])]
            for i, part in enumerate(parts, 1):
                stage = f"裁决定向复查 {role}.{i}" if turn == 3 else f"独立复查 {turn}.{role}.{i}"
                reads.update(blind_read(views, part, role, ask, stage, turn, feedback, isolated=grounded))
            records[role, turn] = measure_role(views, role, turn)

        for i, part in enumerate(batches(pending), 1):
            roles = list(dict.fromkeys(e["role"] for e in part))
            facts = {k: v for role in roles for k, v in lookup(records, role, turn, part).items()}
            evidence = [
                dict({k: v for k, v in e.items() if k != "direction"}, blind=reads[e["id"]]) for e in part
            ]
            if grounded:
                for e, row in zip(part, evidence, strict=True):
                    row["candidate_ids"] = grounding.candidates_for(e, facts)
                    row["text_position"] = {k: v["status"] for k, v in positions[e["id"]].items()}
            header = verification_prompt(grounded)
            if "probes" in views.info:
                header = header.replace('"id":"E1"', '"id":"' + part[0]["id"] + '"')
                header += " 本批 ID 为 " + pack([e["id"] for e in part]) + "，各出现一次。"
            prompt = (
                header
                + (grounding.VERIFY_EXTRA if grounded else "")
                + (VERIFY if four else "")
                + (" 同一事实仅归因不同请用 interpretation，只有互斥的事实才用 conflict。" if resolver else "")
                + "\n核对要点："
                + pack({role: CHECKS[role] for role in roles})
                + "\n工具记录（size 是该轮像素大小，按比例定位。不同轮次的对象编号可能不同。"
                "reliable=false 只能提示复查）：" + pack(facts) + "\n待比对的观察与盲读：" + pack(evidence)
            )
            rows = ask(
                f"自净化复核 {turn}.{i}",
                prompt,
                [views.overview, crop_sheet(part, views, turn, compact=grounded)],
                lambda data, p=part, f=facts: verification(data, p, f, review, enhanced=resolver is not None),
                limit=4096,
            )
            by_id = {row["id"]: row for row in rows}
            for item in part:
                key = item["id"]
                if grounded:
                    effective, assessed = grounding.evaluate(
                        item, reads[key], by_id[key], history[key], facts, positions[key]
                    )
                else:
                    effective = by_id[key]
                    assessed = reliability_tool.assess(item, reads[key], effective, history[key], facts)
                if four:
                    # Location, independent visual agreement, direct tool support.
                    # A confirmed measurement can have zero attribution reward.
                    parts = assessed["components"]
                    score = sum(parts[k] or 0.0 for k in ("localization", "stability", "tool")) / 3
                    assessed["fact_reward"] = 0.0 if assessed["refuted"] else round(score, 4)
                history[key].append(
                    dict(
                        round=turn,
                        reading=reads[key],
                        review=effective,
                        **({"raw_review": by_id[key]} if grounded else {}),
                        feedback=feedback.get(key),
                        assessment=assessed,
                    )
                )
                latest[key] = assessed

        # Resolve globally, including exact duplicates found in different batches.
        evidence_graph.connect(items, history, edges, enhanced=resolver is not None)
        decisions = deepcopy(latest)
        active = evidence_graph.resolve(decisions, edges)
        if grounded:
            grounding.finalize(decisions)
        if resolver:
            for key, decision in decisions.items():
                decision["direction"] = history[key][-1]["review"]["direction"]
        for e in pending:
            key = e["id"]
            event = history[key][-1]
            event["after_graph"] = deepcopy(decisions[key])
            if turn:
                event["resolution_reward"] = int(decisions[key]["status"] != "unsure")
        feedback = feedback_controller.plan(decisions)
        stopped = {}
        if grounded:
            for key in list(feedback):
                why = grounding.stop_reason(history[key], decisions[key])
                if why:
                    stopped[key] = why
                    del feedback[key]
        events.append(
            dict(
                round=turn,
                checked=list(reads),
                **({"stopped": stopped} if grounded else {}),
                pending=list(feedback),
                conflicts=active,
                decisions={k: v["status"] for k, v in decisions.items()},
                **(dict(fact_rewards={k:d["fact_reward"] for k,d in decisions.items()},
                        source_rewards={k:d["reward"] for k,d in decisions.items()}) if four else {}),
            )
        )
        if checkpoint:
            # Save AFTER global conflict resolution and duplicate penalties, before the next model call.
            checkpoint.commit(
                name, round=turn, event=events[-1], decisions=decisions,
                rewards={key: d["reward"] for key, d in decisions.items()},
                **({"fact_rewards": events[-1]["fact_rewards"]} if four else {}),
                history={e["id"]: history[e["id"]][-1] for e in pending},
                edges=sorted(edges), feedback=feedback,
                measurements=[records[role, turn] for role in groups],
                cases=resolver.cases if resolver else [],
            )
        pending = [e for e in items if e["id"] in feedback]

    checked = []
    for item in items:
        key = item["id"]
        decision = decisions[key]
        last = history[key][-1]["review"]
        reason = last["reason"]
        if grounded and "location" in decision["issues"]:
            reason = "OCR 只在目标范围外读到相关文字，不能确认框内存在。模型原判断为 " + reason
        elif decision.get("duplicate_of"):
            reason = f"与 {decision['duplicate_of']} 重复，合并。" + reason
        elif decision["refuted"]:
            reason = "复读与工具均否定了该观察。" + reason
        elif last["alternative_status"] == "explains":
            reason = "正常制图解释成立。" + reason
        elif decision["status"] == "unsure":
            reason = "存在未解决的疑点。" + reason
        checked.append(
            dict(
                id=key,
                status=decision["status"],
                reason=reason,
                direction=last["direction"] if decision["status"] == "keep" else "neutral",
                source_ids=last["source_ids"],
                reward=decision["reward"],
                **(dict(fact_reward=decision["fact_reward"], source_reward=decision["reward"]) if four else {}),
                duplicate_of=decision.get("duplicate_of"),
                **({k: decision[k] for k in ("reliability", "discrimination", "issues")} if grounded else {}),
            )
        )
    log = dict(
        settings=dict(
            max_feedback_rounds=rounds,
            threshold=reliability_tool.MIN_RELIABILITY,
            duplicate_penalty=reliability_tool.DUPLICATE_PENALTY,
            refutation_penalty=reliability_tool.REFUTATION_PENALTY,
        ),
        boxes_xyxy={e["id"]: e["boxes_xyxy"] for e in items},
        measurements=list(records.values()),
        history=history,
        rounds=events,
        relations=[dict(left=a, right=b, kind=kind) for a, b, kind in sorted(edges)],
        unresolved_conflicts=active,
        unresolved_ids=[k for k, d in decisions.items() if d["status"] == "unsure"],
    )
    return checked, log

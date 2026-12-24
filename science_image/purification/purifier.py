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
    proactive = four and grounded and resolver is not None and resolver.options.purification_mode == "active"
    if proactive:
        from . import active_tools
    if four:
        from ..render_four import VERIFY
        from .. import instruments, recovery
    items = [dict(e, boxes_xyxy=boxes_for(e, views), original_size=views.image.size) for e in candidates]
    history = {e["id"]: [] for e in items}
    records, latest, edges, decisions = {}, {}, set(), {}
    active, events, feedback = [], [], {}
    pending = items
    positions = {e["id"]: grounding.location_check(e, views.info) for e in items} if grounded else {}
    # Round 3 is reserved for one targeted read, even when ordinary feedback is disabled.
    for turn in [*range(rounds + 1), *([3] if resolver else [])]:
        supplements = {}
        if proactive and turn in (1, 2) and pending:
            # A tool snapshot precedes the blind read so an interrupted VLM call does
            # not require rerunning the measurements. Restore in the same chain order.
            stage = f"purification_tools_{turn}"
            cached = checkpoint.restore(stage) if checkpoint else None
            if cached:
                supplements = cached["supplements"]
            else:
                supplements = active_tools.collect(views.image, pending, feedback, records, turn, progress)
                if checkpoint:
                    checkpoint.commit(stage, supplements=supplements)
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
            if active and turn < 3:
                continue
            break
        proofs = {}
        round_positions = dict(positions)
        if proactive:
            for item in pending:
                key = item["id"]
                proofs[key] = [h["supplement"] for h in history[key] if "supplement" in h]
                if key in supplements:
                    proofs[key].append(supplements[key])
                round_positions[key] = active_tools.positions_with_hits(positions[key], proofs[key])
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
                def read_subset(subset):
                    label = stage if subset is part else stage + "/" + "-".join(e["id"] for e in subset)
                    return blind_read(views, subset, role, ask, label, turn, feedback, isolated=grounded, active=proactive)
                reads.update(recovery.split_or_mark(part, read_subset, recovery.missing_reading) if four else read_subset(part))
            # In active feedback re-use the original facts and only remeasure the requested targets.
            if supplements:
                records[role, turn] = dict(role=role, round=turn, size=list(views.image.size),
                    facts={}, status="targeted", warnings=[], supplement_refs=[supplements[e["id"]]["ref"] for e in group])
            else:
                records[role, turn] = measure_role(views, role, turn)

        facts_for_review = {}
        def verify_subset(part, stage):
            roles = list(dict.fromkeys(e["role"] for e in part))
            facts = {k: v for role in roles for k, v in lookup(records, role, turn, part).items()}
            for item in part:
                facts_for_review[item["id"]] = facts
            evidence = [
                dict({k: v for k, v in e.items() if k != "direction"}, blind=reads[e["id"]]) for e in part
            ]
            if grounded:
                for e, row in zip(part, evidence, strict=True):
                    if four and "numeric" in row:
                        # Do not bias the reviewer with our signed experimental heuristic.
                        row["numeric"] = {k:v for k,v in row["numeric"].items() if k not in ("score","rule")}
                    row["candidate_ids"] = grounding.candidates_for(e, facts)
                    row["text_position"] = {k: v["status"] for k, v in round_positions[e["id"]].items()}
                    if proactive and proofs[e["id"]]:
                        row["supplements"] = [active_tools.visible(p) for p in proofs[e["id"]]]
            header = verification_prompt(grounded, graded=proactive)
            if proactive and turn:
                header += (" supplements 是已绑定本条的补测，说明它有无解决存疑前提。"
                           "confirmed 只表示复测稳定，neutral 表示复测变为无方向，不能当作反证。"
                           "unstable 表示方向反转或局部测量发生变化。"
                           "OCR 仅核对框内文字。缺测、噪声或浅色笔画不得单独归因。"
                           "source_ids 仍只填工具记录表里的 ID，补测由程序自动关联。")
            if four and turn:
                header += " 此轮专查先前未解决的前提，特别核对数值比较和替代解释是否有依据，不得盲从上轮。"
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
                stage,
                prompt,
                [views.overview, crop_sheet(part, views, turn, compact=grounded)],
                lambda data, p=part, f=facts: verification(data, p, f, review, enhanced=resolver is not None),
                limit=4096,
            )
            return {row["id"]: row for row in rows}

        for i, part in enumerate(batches(pending), 1):
            stage = f"自净化复核 {turn}.{i}"
            def verify(subset):
                suffix = "" if subset is part else "/" + "-".join(e["id"] for e in subset)
                return verify_subset(subset, stage + suffix)
            by_id = recovery.split_or_mark(part, verify, recovery.missing_review) if four else verify(part)
            for item in part:
                key = item["id"]
                if grounded:
                    effective, assessed = grounding.evaluate(
                        item, reads[key], instruments.reconcile(item, by_id[key]) if four else by_id[key],
                        history[key], facts_for_review[key], round_positions[key], graded=proactive
                    )
                else:
                    effective = by_id[key]
                    assessed = reliability_tool.assess(item, reads[key], effective, history[key], facts_for_review[key])
                if four:
                    # Location, independent visual agreement, direct tool support.
                    # A confirmed measurement can have zero attribution reward.
                    parts = assessed["components"]
                    values = [parts[k] for k in ("localization", "stability", "tool")]
                    score = (reliability_tool.available_mean(values) if proactive
                             else sum(v or 0.0 for v in values) / 3)
                    assessed["fact_reward"] = 0.0 if assessed["refuted"] else round(score, 4)
                    instruments.assess(item, assessed, effective, reads[key],
                                       allow_vote=resolver is not None and resolver.options.scope=="binary")
                    if item.get("program_caption"):
                        assessed.update(status="drop", fact_reward=0., direction="neutral", reward=0., discrimination=0.)
                        effective.update(direction="neutral", reason="候选含程序拼图标记，隔离以免误用。")
                    if assessed["status"]!="drop" and (reads[key].get("unavailable") or by_id[key].get("unavailable")):
                        assessed.update(status="unsure", fact_reward=0., direction="neutral", reward=0., discrimination=0.)
                        effective.update(direction="neutral")
                if proactive:
                    active_tools.apply(proofs[key], assessed, effective)
                    assessed.update(active_tools.diagnostics(reads[key], proofs[key]))
                history[key].append(
                    dict(
                        round=turn,
                        reading=reads[key],
                        review=effective,
                        **({"raw_review": by_id[key]} if grounded else {}),
                        feedback=feedback.get(key),
                        **({"supplement": supplements[key]} if key in supplements else {}),
                        assessment=assessed,
                    )
                )
                latest[key] = assessed

        # Resolve globally, including exact duplicates found in different batches.
        evidence_graph.connect(items, history, edges, enhanced=resolver is not None)
        decisions = deepcopy(latest)
        active = evidence_graph.resolve(decisions, edges)
        if resolver:
            for key, decision in decisions.items():
                decision["direction"] = history[key][-1]["review"]["direction"]
        if grounded:
            grounding.finalize(decisions)
        for e in pending:
            key = e["id"]
            event = history[key][-1]
            event["after_graph"] = deepcopy(decisions[key])
            if turn:
                event["resolution_reward"] = int(decisions[key]["status"] != "unsure")
                if key in supplements:
                    prior = history[key][-2]["after_graph"]
                    event["fact_delta"] = round(decisions[key]["fact_reward"] - prior["fact_reward"], 4)
                    event["resolved_from_unsure"] = int(prior["status"] == "unsure" and decisions[key]["status"] != "unsure")
        feedback = feedback_controller.plan(decisions)
        stopped = {}
        if four and turn == 0 and rounds:
            # Ask about alternative explanations for signals that were previously
            # accepted as facts but never tested for attribution.
            for key,d in decisions.items():
                if (d.get("instrument_score") and d["status"]=="keep"
                    and (proactive or history[key][-1]["review"]["alternative_status"]=="na")):
                    feedback[key] = dict(previous_reward=d["reward"],issues=["alternative"],
                        task="独立读取比较对象的边界和可比性。排查分组、分割、压缩、字体和缩放。")
        if grounded:
            for key in list(feedback):
                if proactive and turn in (0, 1):
                    if turn == 1 and key in supplements:
                        result = supplements[key]
                        why = active_tools.stop_after_first(result, decisions[key], history[key])
                        if why:
                            stopped[key] = why
                            del feedback[key]
                            continue
                    # A new parameter or OCR preprocessing can still resolve a stale visual signature.
                    if turn < rounds:
                        continue
                if four and (decisions[key].get("numeric_conflict") or
                             (turn==0 and decisions[key].get("instrument_score"))):
                    continue
                why = grounding.stop_reason(history[key], decisions[key])
                if why:
                    stopped[key] = why
                    del feedback[key]
        if proactive and turn < rounds:
            for item in items:
                key = item["id"]
                if key in feedback:
                    request = active_tools.plan(item, feedback[key]["issues"], turn+1)
                    feedback[key] = dict(feedback[key], tool=request["tool"], variant=request["variant"],
                                         task=request["question"] + "".join(
                                             feedback_controller.HINTS[i] for i in request["issues"]
                                             if i not in ("reading", "alternative", "reliability", "localize")
                                         ))
        if proactive and turn>=rounds:
            for key in feedback:
                stopped[key]="round_limit"
            feedback={}
        events.append(
            dict(
                round=turn,
                checked=list(reads),
                **(dict(supplement_refs={k:p["ref"] for k,p in supplements.items()},
                        supplement_status={k:p["status"] for k,p in supplements.items()},
                        fact_deltas={k:history[k][-1]["fact_delta"] for k in supplements},
                        resolved_from_unsure={k:history[k][-1]["resolved_from_unsure"] for k in supplements})
                   if proactive else {}),
                **({"stopped": stopped} if grounded else {}),
                pending=list(feedback),
                conflicts=active,
                decisions={k: v["status"] for k, v in decisions.items()},
                **(dict(fact_tiers={k:d["fact_tier"] for k,d in decisions.items()},
                        stability_rewards={k:d["stability_reward"] for k,d in decisions.items()},
                        comparability_rewards={k:d["comparability_reward"] for k,d in decisions.items()})
                   if proactive else {}),
                **(dict(fact_rewards={k:d["fact_reward"] for k,d in decisions.items()},
                        anomaly_rewards={k:d["anomaly_reward"] for k,d in decisions.items()},
                        instrument_scores={k:d["instrument_score"] for k,d in decisions.items()},
                        source_rewards={k:d["reward"] for k,d in decisions.items()}) if four else {}),
            )
        )
        if checkpoint:
            # Save AFTER global conflict resolution and duplicate penalties, before the next model call.
            checkpoint.commit(
                name, round=turn, event=events[-1], decisions=decisions,
                rewards={key: d["reward"] for key, d in decisions.items()},
                **({k:events[-1][k] for k in ("fact_rewards","source_rewards","anomaly_rewards","instrument_scores")} if four else {}),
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
        if decision.get("supplement_unstable"):
            change = decision["supplement_change"]
            why = {"neutral": "补测变为无方向，未证实方向反转", "reversed": "补测方向反转",
                   "changed": "补测结果随测量条件改变"}[change]
            reason = why + "，不作为来源证据。复核原意见为 " + reason
        elif grounded and "location" in decision["issues"]:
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
                **(dict(fact_reward=decision["fact_reward"], source_reward=decision["reward"],
                        anomaly_reward=decision["anomaly_reward"],instrument_score=decision["instrument_score"],
                        instrument_vote=decision.get("instrument_vote",False) and decision["status"]=="keep") if four else {}),
                **(dict(fact_tier=decision["fact_tier"], alternative_status=last["alternative_status"],
                        supplements=active_tools.summarize([h["supplement"] for h in history[key] if "supplement" in h]),
                        supplement_unstable=decision.get("supplement_unstable",False),
                        supplement_change=decision.get("supplement_change"),
                        visual_status=decision["visual_status"],
                        measurement_status=decision["measurement_status"],
                        stability_reward=decision["stability_reward"],
                        comparability_reward=decision["comparability_reward"],
                        supplement_cap=decision.get("supplement_cap")) if proactive else {}),
                duplicate_of=decision.get("duplicate_of"),
                **({k: decision[k] for k in ("reliability", "discrimination", "issues")} if grounded else {}),
            )
        )
    log = dict(
        settings=dict(
            max_feedback_rounds=rounds,
            **({"purification_mode": "active" if proactive else "standard"} if four else {}),
            threshold=reliability_tool.MIN_RELIABILITY,
            **(dict(scoring="graded_v5c", fact_thresholds=dict(
                strong=reliability_tool.MIN_RELIABILITY, weak=reliability_tool.MIN_WEAK,
                context=reliability_tool.MIN_CONTEXT)) if proactive else {}),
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

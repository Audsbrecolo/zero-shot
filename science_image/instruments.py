"""Zero-shot, image-local measurements. No filenames, class priors, fitted parameters or labels."""

import re
from collections import defaultdict
from statistics import mean

from .decision.evidence_fusion import components

# These identifiers were previously painted onto the raster by the application.
CAPTION = re.compile(
    r"\b(?:encoding|connections|panels|notation|generation_trace)\s+(?:Z\d|TEXT\d|CONNECT|PANEL)", re.I
)
AI = "ai_generated"


def contrast(native, controls, metric):
    """Signed sensitivity, not probability. Compare only within the present image.

    A two-fold reduction relative to re-rasterization is our fixed working
    criterion for particularly regular rendering. Use the least decisive
    contrast across the two scale controls. Crossing signs means abstention.
    """
    a = native[metric]
    bs = [controls[k][metric] for k in ("resize75", "resize73_jpeg80")]
    return contrast_values(a, bs, controls["white248"][metric])


def contrast_values(a, bs, white):
    """Use each available perturbation once, including a single fresh retest."""
    if not bs or a is None or None in bs or min(bs) <= 0:
        return None, "missing_or_degenerate_control"
    ratios = [(2 * a - b) / (2 * a + b) for b in bs]
    if min(ratios) <= 0 <= max(ratios):
        return 0.0, "scale_sensitive"
    score = min(ratios, key=abs)
    if white is None or any((2 * white - b) * score <= 0 for b in bs):
        return 0.0, "background_sensitive"
    return round(score, 6), "self_control"


def annotate(seeds, info):
    """Only program-created seeds receive a check. Model JSON cannot set this field."""
    from .probes import facts
    from .render_four import render_facts

    render = info["rendering"]
    found = dict(render_facts(render))
    for role in ("encoding", "connections"):
        for n, fact in enumerate(facts(info["probes"], role), 1):
            found[f"{role}.0.probe.{n}"] = fact
    for seed in seeds:
        origin = seed.get("origin_fact", "")
        if origin not in found:
            continue
        v = found[origin]
        kind = v["kind"]
        check = dict(kind=kind, score=None, rule="context_only")
        if kind in ("repeat", "edge"):
            metric = "repeat_score_x1000" if kind == "repeat" else "edge_std"
            score, rule = contrast(render, render["controls"], metric)
            check.update(
                metric=metric,
                native=v[metric],
                controls={k: r[metric] for k, r in v["controls"].items()},
                score=score,
                rule=rule,
                fixed40=v.get("fixed40_score_x1000"),
            )
            if kind == "repeat" and v.get("raw_gray"):
                g = v["raw_gray"]
                equal = g["equal"] == g["pixels"] and g["max_abs"] == 0
                check.update(all_pixels_equal=equal, raw_gray=g)
                seed["finding"] += " 两框灰度逐像素全等。" if equal else " 两框灰度未逐像素全等。"
        elif kind == "bar_count":
            counts, legend = v["counts"], v["legend"]
            diffs = [c - legend for c in counts] if legend >= 2 else []
            check.update(
                counts=counts, legend=legend, differences=diffs, repeats=v["repeats"], trials=v["trials"]
            )
            if diffs:
                check["all_counts_equal_legend"] = not any(diffs)
                seed["finding"] += f" 每组柱数减去色块数为 {diffs}。"
                if any(diffs) and v["repeats"] * 2 > v["trials"]:
                    check.update(
                        rule="count_discrepancy",
                        score=round(mean(d != 0 for d in diffs) * v["repeats"] / v["trials"], 6),
                    )
        seed["numeric"] = check


def reconcile(item, raw):
    """Keep the unmodified response in history. Never feed false arithmetic to the judge."""
    check = item.get("numeric")
    if not check:
        return raw
    # An equality predicate embedded in a negation is not an assertion.
    # Remove just that predicate so another affirmative clause is still checked.
    reason = re.sub(
        r"(?:并非|非|未|不|没有|无法|不能|难以|没)"
        r"(?:达到|检出|确认|证明|显示|观察到|实现|发现|说明|认为|能|是|为|呈现|逐|像素|灰度|级|完全|严格|一一|相互|直接|可|\s)*"
        r"(?:一致|相同|全等|匹配|对应)", "", raw["reason"]
    )
    clauses = re.split(r"[，,。；;！!？?\n]", reason)
    conflict = any(
        (check.get("all_pixels_equal") is False
         and re.search(r"(?:灰度|像素).{0,12}(?:完全一致|完全相同|全等)|逐像素一致", clause))
        or (check.get("all_counts_equal_legend") is False
            and re.search(r"(?:图例(?:色块|项)?(?:数|数量)|柱数|柱子数量|柱子个数).{0,35}(?:匹配|一致|相同|一一对应)", clause))
        for clause in clauses
    )
    if conflict:
        return dict(
            raw,
            status="unsure",
            direction="neutral",
            basis="unknown",
            alternative_status="unresolved",
            reason="复核文字与数值约束冲突。以程序测量为准，需查分割及替代解释。" + item["finding"],
            numeric_conflict=True,
        )
    return raw


def assess(item, decision, effective, reading, *, allow_vote):
    """Separate measured anomaly, fact quality and source reward at every round."""
    check = item.get("numeric")
    score = check.get("score") if check else None
    decision["anomaly_reward"] = max(0.0, score) if score is not None else None
    decision["instrument_score"] = score
    if effective.get("numeric_conflict"):
        decision["numeric_conflict"] = True
        decision["fact_reward"] = 0.0
        decision["status"] = "unsure"
        decision["issues"] = list(dict.fromkeys(decision["issues"] + ["numeric"]))
    if decision.get("fact_tier") == "context":
        return
    if not allow_vote or not score or decision["status"] != "keep" or not reading["visible"]:
        return
    # na may support a provisional weak direction, never a conclusive source.
    # The primary judge must independently check the missing premise.
    if (
        effective["alternative_status"] not in ("ruled_out", "na")
        or effective["tool"] != "supports"
        or item["origin_fact"] not in decision["matched_sources"]
    ):
        return
    direction = AI if score > 0 else "real"
    if decision["direction"] not in ("neutral", direction):
        decision.update(direction="neutral", discrimination=0.0, reward=0.0, status="unsure")
        decision["issues"].append("numeric")
    else:
        disc = round(0.5 * abs(score), 6)
        decision.update(
            direction=direction,
            discrimination=disc,
            instrument_vote=True,
            reward=round(decision["reliability"] * disc, 6)
            if effective["alternative_status"] == "ruled_out"
            else 0.0,
        )
    effective["direction"] = decision["direction"]


def panel(candidates, reviews, log, premises=None):
    """Keep an independent instrument ledger even when a visual interpretation is inconclusive.

    Scores in this ledger are diagnostic. Only verified votes enter the primary fusion.
    Repeated/linked items, both rendering metrics and all their transforms share one group.
    """
    links = components(log)
    groups = defaultdict(list)
    records = []
    for e in candidates:
        key, origin = e["id"], e.get("origin_fact")
        if not origin:
            continue
        row = reviews[key]
        last = log["history"][key][-1]
        check = e.get("numeric", {})
        record = dict(
            id=key,
            origin=origin,
            group=links[key][0],
            check=check,
            finding=e["finding"],
            alternative=e["alternative"],
            status=row["status"],
            reason=None,
        )
        records.append(record)
        if row.get("supplement_unstable"):
            record["reason"] = "supplement_unstable"
        elif row.get("fact_tier") == "context" or row.get("alternative_status") == "explains":
            record["reason"] = "context_only"
        elif (premises or {}).get(key, {}).get("result") == "explains":
            record["reason"] = "explained"
        elif row["status"] == "drop" or set(row["issues"]) & {"conflict", "location"}:
            record["reason"] = "excluded"
        elif last["review"]["tool"] == "contradicts" or last["review"]["alternative_status"] == "explains":
            record["reason"] = "contested"
        elif last["review"]["visual"] == "disagree" and not last["review"].get("numeric_conflict"):
            record["reason"] = "contested"
        elif not check.get("score"):
            record["reason"] = check.get("rule", "context_only")
        else:
            groups[record["group"]].append(record)
    totals = {}
    for group, entries in groups.items():
        values = [entry["check"]["score"] for entry in entries]
        # No manufacture of independent votes from several versions of one measurement.
        totals[group] = dict(ids=[r["id"] for r in entries], score=round(mean(values), 6))
    return dict(
        version=2,
        records=records,
        groups=totals,
        score=round(mean(g["score"] for g in totals.values()), 6) if totals else None,
    )


def binary_choice(instruments, blocked):
    """Forced binary comparison only. Never change the primary abstention."""
    value = instruments["score"]
    if not value or blocked:
        return None
    ids = [i for group in instruments["groups"].values() for i in group["ids"]]
    return dict(
        label=AI if value > 0 else "real",
        basis="instrument_screen",
        evidence_ids=ids,
        score=value,
        explanation=f"仅作强制二分类。工具组等权均值 {value:+.6f}，正值偏生成，负值偏真实。"
        "来源尚未确证，缩放、压缩、作图错误和分割误差可能造成相同现象。",
    )

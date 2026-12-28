"""Flatten each completed render_four report without losing rejected evidence."""

from .checkpoints import atomic_text
from .evidence import pack


def records(report):
    image = report["image"]
    log = report["purification"]
    render = image["rendering"]
    yield dict(
        record_type="render_summary",
        **{k: v for k, v in render.items() if k not in ("pairs", "windows")},
    )
    if image.get("routing", {}).get("version"):
        yield dict(record_type="main_agent", **image["routing"])
    for role,name in report["agent_names"].items():
        yield dict(record_type="agent", role=role, agent=name, checked=report["inspections"][role],
                   ids=[e["id"] for e in report["candidates"] if e["role"]==role])
    for history in log["history"].values():
        for entry in history:
            if "supplement" in entry:
                yield dict(record_type="purification_tool", **entry["supplement"],
                           fact_delta=entry["fact_delta"], resolved_from_unsure=entry["resolved_from_unsure"])
    for event in log["rounds"]:
        yield dict(record_type="purification_round", **event)
    if "evidence_judge" in report["decision"]:
        yield dict(record_type="evidence_judge", **report["decision"]["evidence_judge"])
    if "adaptive" in report["decision"]:
        audit = report["decision"]
        yield dict(record_type="render_judge", **audit["adaptive"], proposal=audit.get("initial"),
                   hypotheses=audit["hypotheses"], counterfactual=audit["counterfactual"],
                   stability=audit["stability"], reward=audit["reward"], blocking=audit["blocking"])
    yield dict(record_type="decision", verdict=report["verdict"], binary=report.get("binary_comparison"),
               instruments=report["decision"].get("instruments"), fusion=report["decision"]["fusion"],
               outcome=report["decision"]["outcome"], reward=report["decision"].get("reward"),
               premise_checks=report["decision"].get("premise_checks"),format_notes=report["format_notes"])
    reviews = {r["id"]: r for r in report["reviews"]}
    cited = set(report["verdict"]["evidence_ids"])
    for candidate in report["candidates"]:
        key = candidate["id"]
        yield dict(
            record_type="candidate",
            **candidate,
            agent=report["agent_names"][candidate["role"]],
            boxes_xyxy=log["boxes_xyxy"][key],
            review=reviews[key],
            history=log["history"][key],
            assessment=report["decision"]["assessments"].get(key),
            cited=key in cited,
        )
    for group in log["measurements"]:
        for key, fact in group["facts"].items():
            yield dict(record_type="tool_fact", id=key, **fact)
    for kind, items in (
        ("render_pair", render["pairs"]),
        ("edge_window", render["windows"]),
        ("trace_patch", image["generation_trace"]["patches"]),
    ):
        for item in items:
            yield dict(record_type=kind, **item)


def save_evidence(report, path):
    dest = path.with_suffix(".evidence.jsonl")
    if dest == path:
        dest = path.with_name(path.name + ".evidence.jsonl")
    with atomic_text(dest) as fp:
        for record in records(report):
            fp.write(
                pack(dict(image_sha256=report["image"]["sha256"], **record)) + "\n"
            )
    return dest

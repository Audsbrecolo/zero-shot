"""Resolve conflicting facts and prevent repeated observations from becoming votes."""

import unicodedata
from itertools import combinations

from .reliability_tool import merged


def _norm(s):
    # Preserve signs, decimal points, units and case.
    return " ".join(unicodedata.normalize("NFC", s).split())


def connect(items, history, edges, *, enhanced=False):
    """Combine exact cross-batch matches with explicit within-batch links."""
    for first, second in combinations(items, 2):
        a, b = first["id"], second["id"]
        ra, rb = history[a][-1]["review"], history[b][-1]["review"]
        same_place = first["boxes_xyxy"] == second["boxes_xyxy"] and _norm(first["location"]) == _norm(
            second["location"]
        )
        same_fact = same_place and _norm(first["finding"]) == _norm(second["finding"])
        opposite = {ra["direction"], rb["direction"]} == {"real", "ai_generated"}
        links = {ra["relations"].get(b), rb["relations"].get(a)} - {None}
        if set(ra["source_ids"]) & set(rb["source_ids"]):
            links.add("dependency")
        if same_fact:
            links.add("duplicate")
        if enhanced and ("interpretation" in links or ("duplicate" in links and opposite)):
            # The fact is shared, the source attribution differs. Retain both readings for arbitration.
            if same_fact:
                links.discard("conflict")
            links.discard("duplicate")
            links.add("interpretation")
            edges.discard((a, b, "duplicate"))
        elif "duplicate" in links and opposite:
            links.add("conflict")
        for kind in links:
            edges.add((a, b, kind))


def resolve(decisions, edges):
    active = []
    neighbors = {k: set() for k in decisions}
    for a, b, kind in sorted(edges):
        x, y = decisions[a], decisions[b]
        if kind == "conflict" and "drop" not in (x["status"], y["status"]):
            active.append([a, b])
            for d in (x, y):
                d["status"] = "unsure"
                if "conflict" not in d["issues"]:
                    d["issues"].append("conflict")
        if kind == "duplicate":
            neighbors[a].add(b)
            neighbors[b].add(a)
    # A bridge between claims does not prove identity. Only merge direct matches.
    winners = set()
    for key in sorted(decisions, key=lambda k: -decisions[k]["reward"]):
        if decisions[key]["status"] != "keep":
            continue
        seen = winners & neighbors[key]
        if seen:
            merged(decisions[key], min(seen))
        else:
            winners.add(key)
    return active

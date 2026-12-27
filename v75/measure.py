"""One shared selection for each ablation. No category, truth or scoring file is read."""

import sys, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "v7"))
import run as v7
import numpy as np
from consistency import objects, measure, semantic
import glyphs


def selected(row, source, report):
    pools = {p["pool"]: p for p in source["pools"] if p["selected"]}
    if report is None:
        return [(p, "unverified", p["items"]) for p in pools.values()]
    if (
        report["version"] != v7.VERSION
        or row["sha256"] != report["sha256"]
        or report["file"] != row["file"]
        or sorted(c["pool"] for c in report["checks"]) != sorted(pools)
    ):
        raise ValueError("V7 input mismatch " + row["file"])
    groups = []
    for c in report["checks"]:
        p = pools[c["pool"]]
        if c["kind"] != p["kind"] or c["items"] != p["items"]:
            raise ValueError("mismatched candidates")
        if c["status"] == "invalid_reply":
            continue
        if c["status"] not in ("grouped", "no_match"):
            raise ValueError("unexpected status")
        gs = [dict(role=g["role"], ids=g["ids"]) for g in c["groups"]]
        semantic.parse(dict(groups=gs, excluded=c["excluded"], reason=c["reason"]), p)
        for g in gs:
            groups.append((p, g["role"], [x for x in p["items"] if x["id"] in g["ids"]]))
    return groups


def compute(row, path, report=None):
    v7.verify(path, row)
    source = v7.source(row)
    groups = selected(row, source, report)
    gray = None
    records = []
    for j, (pool, role, items) in enumerate(groups, 1):
        ids = [x["id"] for x in items]
        if pool["kind"] == "glyph":
            if gray is None:
                gray = np.asarray(objects.read_image(path).convert("L"))
            tests = glyphs.examine(gray, items)
        else:
            tests = measure.measure(pool, None, ids)["tests"]
            for t, obj in zip(tests, items):
                t["box"] = obj["box"]
                t["raw"] = t.pop("metrics")
                t["metrics"] = {k: v["deviation"] / (1 + v["deviation"]) for k, v in t["raw"].items()}
        records.append(
            dict(
                id="E" + str(j),
                pool=pool["pool"],
                kind=pool["kind"],
                family=pool["family"],
                role=role,
                n=len(items),
                tests=tests,
            )
        )
    return dict(
        file=row["file"],
        sha256=row["sha256"],
        mode="cpu" if report is None else "grouped",
        invalid_pools=(
            0 if report is None else sum(c["status"] == "invalid_reply" for c in report["checks"])
        ),
        groups=records,
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

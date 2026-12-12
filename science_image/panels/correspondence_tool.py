"""Propose row/column relationships. Titles and model hints remain distinguishable."""

from itertools import combinations


def link(panels, kind):
    for p in panels:
        role = p.get("title_role", "unknown")
        p["role"] = role if role != "unknown" else p["role_hint"]
        p["role_source"] = "ocr" if role != "unknown" else "hint"
    if kind == "comparison":
        for p in panels:
            # A heading above row one may describe the entire column.
            top = next((q for q in panels if q["row"] == 1 and q["col"] == p["col"]), None)
            if top and p["role"] == "unknown" and top.get("title_role", "unknown") != "unknown":
                p["role"] = top["title_role"]
                p["role_source"] = "column"
    links = []
    for a, b in combinations(panels, 2):
        row = a["row"] == b["row"]
        col = a["col"] == b["col"]
        if not (row or col) and kind not in ("zoom", "mask"):
            continue
        if b["role"] == "input" or (a["role"] in ("mask", "zoom", "gt") and b["role"] != "gt"):
            a, b = b, a
        target = b["role"]
        if target in ("mask", "zoom") or (len(panels) == 2 and kind in ("mask", "zoom")):
            relation = target if target in ("mask", "zoom") else kind
        elif a["role"] == "input" and target in ("baseline", "output", "gt"):
            relation = "input_to_result"
        elif target == "gt" and a["role"] in ("baseline", "output"):
            relation = "result_to_reference"
        elif row and kind == "comparison":
            relation = "same_row"
        else:
            continue
        links.append(
            dict(
                pair=[a["id"], b["id"]], relation=relation, axis="row" if row else "column" if col else "hint"
            )
        )
    return links

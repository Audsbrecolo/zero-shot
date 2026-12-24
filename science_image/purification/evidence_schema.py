"""Validate locations and require precisely one verification result per real ID."""

import math

from ..views import contact_sheet


def boxes_for(item, views):
    # comparison_boxes are program-generated from the measured glyph segments.
    # observation() never accepts arbitrary pixel boxes from model responses.
    if item.get("comparison_boxes"):
        return [list(b) for b in item["comparison_boxes"]]
    if "box1000" not in item:
        return [list(b) for b in views.boxes[item["region"]]]
    a, b, c, d = item["box1000"]
    w, h = views.image.size
    return [
        [math.floor(w * a / 1000), math.floor(h * b / 1000), math.ceil(w * c / 1000), math.ceil(h * d / 1000)]
    ]


def crop_sheet(items, views, turn, *, compact=False, magnify=()):
    crops, seen = [], {}
    for item in items:
        for n, (a, b, c, d) in enumerate(boxes_for(item, views), 1):
            margin = (0, 0.12, 0.28, 0.42)[turn]
            dx, dy = math.ceil((c - a) * margin), math.ceil((d - b) * margin)
            rect = (
                max(0, a - dx),
                max(0, b - dy),
                min(views.image.width, c + dx),
                min(views.image.height, d + dy),
            )
            if compact and rect in seen:
                index = seen[rect]
                label, patch = crops[index]
                crops[index] = (label + "," + item["id"], patch)
                continue
            if compact:
                seen[rect] = len(crops)
            patch = views.image.crop(rect)
            if compact and max(patch.size) < 112:
                # Preserve crop bounds and original pixels during targeted rereads.
                larger = item["id"] in magnify
                scale = min(16 if larger else 8, (224 if larger else 112) // max(patch.size))
                patch = patch.resize((patch.width * scale, patch.height * scale), resample=0)
            patch.thumbnail((448, 448))
            label = item["id"] if compact else f"{item['id']} / {n}"
            crops.append((label, patch))
    return contact_sheet(crops, side=448, labels="rendering" not in views.info)


def readings(data, ids, *, deduplicate=False, paired=()):
    rows = data.get("readings") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError("readings 必须是数组。")
    result = {}
    originals = {}
    for row in rows:
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or key not in ids:
            raise ValueError("每个复查 ID 必须只出现一次。")
        if (
            type(row.get("visible")) is not bool
            or not isinstance(row.get("reading"), str)
            or not row["reading"].strip()
        ):
            raise ValueError("需返回 visible 布尔值和非空 reading。")
        if key in result:
            # Validate every copy first. In particular, True == 1 in Python.
            if not deduplicate or row != originals[key]:
                raise ValueError(f"{key} 重复或读数不一致。请逐框核对后合并为一条读数。")
            result[key]["duplicates_removed"] = result[key].get("duplicates_removed", 0) + 1
            continue
        originals[key] = row
        result[key] = dict(visible=row["visible"], reading=row["reading"].strip())
        if key in paired:
            # Compatibility: a missing/invalid optional field cannot certify a pair.
            value = row.get("comparability")
            result[key]["comparability"] = (
                value if row["visible"] and value in ("valid", "invalid") else "unclear"
            )
    if set(result) != set(ids):
        raise ValueError("缺少复查 ID。")
    return result


def _local_boxes(fact):
    value = fact["value"]
    boxes = [value[k] for k in ("box", "mark_box", "label_box") if value.get(k)]
    for k in ("first", "second"):
        glyph = value.get(k)
        if isinstance(glyph, dict) and glyph.get("box"):
            boxes.append(glyph["box"])
    frame = value.get("frame") or {}
    ox, oy = frame.get("origin", (0, 0))
    sx, sy = frame.get("scale", (1, 1))
    w, h = fact["size"]
    for x, y, u, v in boxes:
        yield ((ox + x * sx) / w, (oy + y * sy) / h, (ox + u * sx) / w, (oy + v * sy) / h)


def relevance(item, fact):
    """Rank by intersection over union. A non-spatial fact gets lower priority."""
    if item["role"] != fact["role"]:
        return -1
    targets = item.get("boxes_xyxy", [])
    w, h = item.get("original_size", (1, 1))
    if "box1000" in item:
        targets = [item["box1000"]]
        w = h = 1000
    local = list(_local_boxes(fact))
    if not targets or not local:
        return 0
    best = -1
    for left, top, right, bottom in targets:
        a, b, c, d = left / w, top / h, right / w, bottom / h
        for x, y, u, v in local:
            overlap = max(0, min(u, c) - max(x, a)) * max(0, min(v, d) - max(y, b))
            if overlap:
                best = max(best, overlap / ((u - x) * (v - y) + (c - a) * (d - b) - overlap))
    return best


def relevant(item, fact):
    return relevance(item, fact) >= 0


def verification(data, items, facts, review, *, enhanced=False):
    ids = [e["id"] for e in items]
    by_id = {e["id"]: e for e in items}
    checked = review(data, ids)
    for row, raw in zip(checked, data["reviews"], strict=True):
        key = row["id"]
        for field, choices in (
            ("visual", ("agree", "disagree", "unclear")),
            ("tool", ("supports", "contradicts", "unclear", "na")),
            ("alternative_status", ("ruled_out", "explains", "unresolved", "na")),
        ):
            if raw.get(field) not in choices:
                raise ValueError(f"{key} 的 {field} 只能为 {choices}。")
            row[field] = raw[field]
        refs = raw.get("source_ids", [])
        if not isinstance(refs, list) or any(
            not isinstance(k, str) or k not in facts or not relevant(by_id[key], facts[k]) for k in refs
        ):
            raise ValueError(f"{key} 只能引用该角色本轮实际展示且位置相关的工具记录。")
        row["source_ids"] = list(dict.fromkeys(refs))
        if raw.get("basis") in ("ordinary", "unknown", "artifact", "provenance"):
            row["basis"] = raw["basis"]
        if (row["tool"] == "na") != (not refs):
            raise ValueError("评价工具支持度须给出实际 source_ids，不适用时用 na 和 []。")
        links = raw.get("relations", {})
        kinds = ("duplicate", "support", "conflict", "dependency") + (("interpretation",) if enhanced else ())
        if not isinstance(links, dict) or any(
            k not in ids or k == key or v not in kinds
            for k, v in links.items()
        ):
            raise ValueError("relations 只能关联本批其他 ID，使用规定的关系。")
        row["relations"] = links
    return checked

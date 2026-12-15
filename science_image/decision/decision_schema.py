"""Evidence references are local to a call. Never accept an ID outside the supplied subset."""


def field(obj, key, choices=None):
    s = obj.get(key) if isinstance(obj, dict) else None
    if not isinstance(s, str) or not s.strip() or (choices is not None and s.strip() not in choices):
        raise ValueError(f"{key} 须为非空文本。" if choices is None else f"{key} 仅可用 {list(choices)}。")
    return s.strip()


def indexed(obj, field_name, keys):
    rows = obj.get(field_name) if isinstance(obj, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f"{field_name} 必须为列表。")
    result = {}
    for row in rows:
        key = field(row, "id", keys)
        if key in result:
            raise ValueError(f"{key} 重复。")
        result[key] = row
    if set(result) != set(keys):
        raise ValueError(f"{field_name} 必须完整覆盖 {list(keys)}。")
    return result


def references(obj, names, cards):
    used = set()
    selected = {}
    for name in names:
        values = obj.get(name) if isinstance(obj, dict) else None
        if not isinstance(values, list):
            raise ValueError(f"{name} 需要 ID 数组。")
        for key in values:
            if not isinstance(key, str) or key not in cards or key in used:
                raise ValueError(f"{name} 仅可引用本次展示的 ID，各一次且不同数组不能重叠。")
            used.add(key)
        selected[name] = values
    return selected


def parse_decision(data, cards, labels):
    label = field(data, "label", (*labels, "uncertain"))
    refs = references(data, ("evidence_ids", "counter_ids"), cards)
    ids = refs["evidence_ids"]
    if len({cards[i]["group"] for i in ids}) != len(ids):
        raise ValueError("每个证据组至多引用一条支持记录。")
    if label != "uncertain" and any(cards[i]["vote"] != label for i in ids):
        raise ValueError("支持 ID 必须与裁决方向一致，中性线索仅辅助说明。")
    if label != "uncertain" and any(cards[i]["vote"] in (None, label) for i in refs["counter_ids"]):
        raise ValueError("反证必须有与裁决不同的来源方向。")
    return dict(
        label=label,
        **refs,
        explanation=field(data, "explanation"),
        alternative_analysis=field(data, "alternative_analysis"),
    )


def abstain(reason):
    return dict(label="uncertain", evidence_ids=[], explanation=reason)

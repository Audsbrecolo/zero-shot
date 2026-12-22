"""Isolate schema failures, never catch CUDA, network or filesystem failures."""


class InvalidReply(ValueError):
    pass


DEFAULTS = {
    "图表取证规划": dict(chart="other", x_scale="none", y_scale="none", plot=[0, 0, 1000, 1000], tools=[]),
    "连接关系规划": dict(diagram="other", roi=[0, 0, 1000, 1000], nodes=[], tools=[]),
    "面板与对应关系规划": dict(kind="other", panels=[], focus=None, tools=[]),
    "文字与符号规划": dict(kind="other", boxes=[], tools=[]),
}


def split_or_mark(items, run, missing):
    """A malformed batch cannot remove an unrelated item's valid measurement."""
    try:
        return run(items)
    except InvalidReply:
        if len(items) == 1:
            key = items[0]["id"]
            return {key: missing(key)}
        middle = len(items) // 2
        return split_or_mark(items[:middle], run, missing) | split_or_mark(items[middle:], run, missing)


def missing_review(key):
    return dict(
        id=key,
        status="unsure",
        direction="neutral",
        basis="unknown",
        reason="复核回复未通过格式验证，无有效结论。",
        visual="unclear",
        tool="na",
        alternative_status="unresolved",
        source_ids=[],
        relations={},
        unavailable=True,
    )


def missing_reading(key):
    return dict(visible=False, reading="独立复查格式无效，未取得读数。", unavailable=True)

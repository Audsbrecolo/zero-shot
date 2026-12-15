"""Blind re-inspection prompts exclude prior guesses, scores and source labels."""

HINTS = {
    "reading": "扩大上下文，核实局部对象、读数及其归属。看不清请明确标记。",
    "tool": "核对测量对象、相邻元素和边界，注意识别或定位误差。",
    "alternative": "主动检查正常制图方式，并给出支持或排除它的可见依据。",
    "reliability": "在局部与全图分别确认同一关系，无法确认时不要推测。",
    "conflict": "检查是否混用了不同子图、尺度、参照物或方向。",
}


def plan(decisions):
    return {
        key: dict(
            previous_reward=d["reward"], issues=d["issues"], task="".join(HINTS[i] for i in d["issues"])
        )
        for key, d in decisions.items()
        if d["status"] == "unsure"
    }

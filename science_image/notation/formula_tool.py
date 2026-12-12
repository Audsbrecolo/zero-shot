"""Screen transcriptions for structural issues, without executing TeX."""

import re
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _model():
    from paddleocr import FormulaRecognition

    return FormulaRecognition(model_name="PP-FormulaNet-S", device="cpu")


def check(text):
    stack, flags = [], []
    close = {")": "(", "]": "[", "}": "{"}
    for i, char in enumerate(text):
        if i and text[i - 1] == "\\":
            continue
        if char in close.values():
            stack.append(char)
        elif char in close and (not stack or stack.pop() != close[char]):
            flags.append("unpaired_closer")
    if stack:
        flags.append("unpaired_opener")
    if re.search(r"[\^_]\s*(?:$|[=+\^_)}\]]|\{\s*\})", text):
        flags.append("missing_script")
    if re.search(r"(?:[=+−×÷*/-]|\\(?:times|cdot|div))\s*$|(?:[=×÷*/])\s*[=×÷*/]", text):
        flags.append("operator_context")
    return dict(
        text=text,
        flags=list(dict.fromkeys(flags)),
        scripts=re.findall(r"[\^_]\s*(?:\{[^{}]*\}|\S)|[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+|[₀-₉]+", text),
    )


def analyze(region, crop, use_model, warnings):
    result = {}
    if region["text"]:
        result["ocr"] = check(region["text"])
    if use_model:
        try:
            page = next(iter(_model().predict(input=np.asarray(crop)[:, :, ::-1].copy(), batch_size=1)))
            latex = page["rec_formula"].strip()
            if not latex or len(latex) > 1024:
                raise ValueError("empty or oversized formula")
            result["latex"] = check(latex)
        except (
            OSError,
            RuntimeError,
            ValueError,
            ImportError,
            KeyError,
            TypeError,
            AttributeError,
            StopIteration,
        ) as exc:
            warnings.append(f"{region['id']} PP-FormulaNet-S 不可用 ({type(exc).__name__})")
    return result

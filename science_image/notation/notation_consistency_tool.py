"""Find comparison candidates among labels selected for the same role."""

import unicodedata
from itertools import combinations

from rapidfuzz.distance import Levenshtein

CONFUSABLES = str.maketrans({"0": "O", "1": "l", "I": "l", "µ": "μ", "u": "μ", "ν": "v", "ρ": "p"})


def compare(regions):
    result = []
    for first, second in combinations(regions, 2):
        a, b = (unicodedata.normalize("NFC", r["text"]).strip() for r in (first, second))
        if not a or not b:
            continue
        if a == b:
            kind = "same"
        elif a.casefold() == b.casefold():
            kind = "case_or_variant"
        elif a.translate(CONFUSABLES) == b.translate(CONFUSABLES):
            kind = "confusable"
        elif Levenshtein.distance(a, b) <= max(1, max(len(a), len(b)) // 5):
            kind = "near_match"
        else:
            continue
        changes = [dict(op=tag, first=i, second=j) for tag, i, j in Levenshtein.editops(a, b)][:8]
        result.append(
            dict(
                regions=[first["id"], second["id"]],
                kind=kind,
                edits=changes,
                uncertain=any(r["status"] != "agree" for r in (first, second)),
            )
        )
    return result

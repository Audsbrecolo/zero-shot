"""Threshold-free development metrics. A positive instance is a forgery."""

import numpy as np


def ranking(labels, scores):
    """AUROC with half credit for ties and AP at distinct score thresholds."""
    y, x = np.asarray(labels), np.asarray(scores, dtype=float)
    if (x.ndim != 1 or y.shape != x.shape or not np.isfinite(x).all()
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("expected aligned binary labels and finite scores")
    positives = int(y.sum())
    negatives = len(y) - positives
    result = dict(n=len(y), positives=positives, auroc=None, ap=None)
    if not positives or not negatives:
        return result
    order = np.argsort(-x)
    end = np.r_[np.flatnonzero(np.diff(x[order])), len(y) - 1]
    tp = np.cumsum(y[order])[end]
    fp = end + 1 - tp
    dp, dn = np.diff(np.r_[0, tp]), np.diff(np.r_[0, fp])
    result["auroc"] = float(np.sum(dn * (tp - dp * 0.5)) / (positives * negatives))
    result["ap"] = float(np.sum(dp * tp / (tp + fp)) / positives)
    return result


def operating_point(labels, scores, threshold):
    """Only use caller-specified, predeclared thresholds, no fitting on this set."""
    if not np.isfinite(threshold):
        raise ValueError("non-finite threshold")
    y = np.asarray(labels, dtype=bool)
    pos = np.asarray(scores) >= threshold
    return dict(threshold=threshold, fp=int(pos[~y].sum()), fn=int((~pos[y]).sum()),
                fpr=float(pos[~y].mean()) if (~y).any() else None,
                recall=float(pos[y].mean()) if y.any() else None)


def summarize(rows, thresholds=None):
    if not rows:
        raise ValueError("empty evaluation")
    groups = {"all": rows}
    for col in ("category", "with_text", "v5c_eligible"):
        for value in sorted({r[col] for r in rows if r.get(col) is not None}):
            groups[f"{col}={value}"] = [r for r in rows if r.get(col) == value]
    for kind in ("partial_ai", "ai_generated"):
        if any(r["truth"] == kind for r in rows):
            groups[kind + "_vs_real"] = [r for r in rows if r["truth"] in (kind, "real")]
    out = {}
    for name, subset in groups.items():
        labels = [int(r["truth"] != "real") for r in subset]
        out[name] = {}
        for method in ("rigid", "warpad"):
            scores = [r[method] for r in subset]
            metrics = ranking(labels, scores)
            if thresholds and method in thresholds:
                metrics.update(operating_point(labels, scores, thresholds[method]))
            out[name][method] = metrics
    return out


def paired_auc(rows, replicates=2000):
    """AEGIS only. All three images of a source travel together in resampling."""
    grouped = {}
    for r in rows:
        grouped.setdefault(r["source_id"], []).append(r)
    if not grouped or any(sorted(r["truth"] for r in group) !=
                          ["ai_generated", "partial_ai", "real"] for group in grouped.values()):
        raise ValueError("expected complete AEGIS triplets")
    rng = np.random.default_rng(2026)
    n = len(grouped)
    draws = rng.integers(n, size=(replicates, n))
    samples = {}
    for method in ("rigid", "warpad"):
        scores = np.array([[r[method] for r in sorted(group, key=lambda r: r["truth"])]
                           for group in grouped.values()])
        delta = scores[:, None, :2] - scores[None, :, 2:3]
        concordance = ((delta > 0) + 0.5 * (delta == 0)).mean(axis=2)
        counts = np.array([np.bincount(draw, minlength=n) for draw in draws])
        samples[method] = ((counts @ concordance) * counts).sum(axis=1) / n**2
    samples["warpad_minus_rigid"] = samples["warpad"] - samples["rigid"]
    return dict(n_sources=n, replicates=replicates, seed=2026,
                percentile_95={k: np.quantile(v, [0.025, 0.975]).tolist()
                               for k, v in samples.items()})

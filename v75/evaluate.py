"""Post-hoc development-set statistics. Labels never enter the measurement functions."""

import csv
import numpy as np
from measure import v7, ROOT
from fusion import SCORES


def labels():
    result = {}
    for name in ("scifig125", "aegis120"):
        folder = ROOT if (ROOT / (name + ".csv")).is_file() else ROOT / "experiments/rtx3090"
        with (folder / (name + ".csv")).open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                assert row["sha256"] not in result and row["truth"] in (
                    "partial_ai",
                    "real",
                    "ai_generated",
                )
                result[row["sha256"]] = (name, row["truth"])
    if len(result) != 245:
        raise ValueError("expected 245 labels")
    return result


def pairmat(y, x):
    pos = x[y == 1, None]
    neg = x[y == 0][None, :]
    return (pos > neg).astype(float) + 0.5 * (pos == neg)


def metrics(rows, key):
    count = len(rows)
    x = np.asarray([r[key] for r in rows], dtype=float)
    y = np.asarray([r["truth"] != "real" for r in rows], dtype=int)
    npos = int(y.sum())
    nneg = count - npos
    rec = dict(
        score=key,
        n=count,
        real=nneg,
        positive=npos,
        auroc=None,
        ap=None,
        fpr_at_80tpr=None,
        fp=None,
        tpr=None,
        threshold_dev_only=None,
    )
    if not nneg or not npos:
        return rec
    # Move all tied scores together, without interpolation.
    ap = 0.0
    last = 0
    for level in sorted(set(x), reverse=True):
        mask = x >= level
        tp = int(y[mask].sum())
        fp = int(mask.sum()) - tp
        ap += (tp - last) * tp / ((tp + fp) * npos)
        if tp / npos >= 0.8 and rec["fp"] is None:
            rec.update(fpr_at_80tpr=fp / nneg, fp=fp, tpr=tp / npos, threshold_dev_only=float(level))
        last = tp
    rec.update(auroc=float(pairmat(y, x).mean()), ap=ap)
    return rec


def delta(rows, key, ref):
    paired = [r for r in rows if r[key] is not None and r[ref] is not None]
    y = np.asarray([r["truth"] != "real" for r in paired], int)
    pos = int(y.sum())
    neg = len(y) - pos
    rec = dict(
        score=key, baseline=ref, n=len(paired), real=neg, positive=pos, delta_auc=None, lo=None, hi=None
    )
    if not pos or not neg:
        return rec
    mat = lambda k: pairmat(y, np.asarray([r[k] for r in paired]))
    diff = mat(key) - mat(ref)
    rec["delta_auc"] = float(diff.mean())
    if min(pos, neg) < 5:
        return rec
    rng = np.random.default_rng(751)
    a = rng.multinomial(pos, np.full(pos, 1 / pos), size=2000)
    b = rng.multinomial(neg, np.full(neg, 1 / neg), size=2000)
    draws = ((a @ diff) * b).sum(1) / (pos * neg)
    rec["lo"], rec["hi"] = map(float, np.quantile(draws, [0.025, 0.975]))
    return rec


def export(out, docs):
    scores = []
    for doc in docs:
        groups = doc["groups"]
        rec = dict(
            file=doc["file"],
            sha256=doc["sha256"],
            mode=doc["mode"],
            invalid_pools=doc["invalid_pools"],
            groups=len(groups),
            glyph_groups=sum(g["kind"] == "glyph" for g in groups),
            channels=len(doc["fusion"]["votes"]),
            **doc["fusion"]["scores"]
        )
        scores.append(rec)
    v7.writecsv(out / "scores.csv", scores)
    truth = labels()
    data = []
    for row in scores:
        dataset, label = truth[row["sha256"]]
        if not row["file"].startswith(dataset + "/"):
            raise ValueError("label/data mismatch")
        data.append(dict(row, dataset=dataset, truth=label))
    if len({r["sha256"] for r in data}) != len(data):
        raise ValueError("repeated image")
    stats = []
    diff = []
    for dataset in ["scifig125", "aegis120", "aegis_entire", "aegis_partial"]:
        pool = [
            r
            for r in data
            if r["dataset"] == dataset
            or (dataset == "aegis_entire" and r["dataset"] == "aegis120" and r["truth"] != "partial_ai")
            or (dataset == "aegis_partial" and r["dataset"] == "aegis120" and r["truth"] != "ai_generated")
        ]
        if not pool:
            continue
        valid = [r for r in pool if not r["invalid_pools"]]
        common = [r for r in valid if all(r[k] is not None for k in SCORES)]
        for cohort in ("available", "shared"):
            for key in SCORES:
                rows = common if cohort == "shared" else [r for r in valid if r[key] is not None]
                stat = dict(
                    dataset=dataset,
                    cohort=cohort,
                    total=len(pool),
                    invalid=len(pool) - len(valid),
                    coverage=len(rows) / len(pool),
                    **metrics(rows, key)
                )
                stats.append(stat)
                if cohort == "available" and dataset in ("scifig125", "aegis120"):
                    print(
                        dataset,
                        key,
                        stat["n"],
                        stat["real"],
                        stat["auroc"],
                        stat["ap"],
                        stat["fpr_at_80tpr"],
                    )
        for key, base in [
            ("v73_multi", "v72_pixel"),
            ("v74_error", "v72_pixel"),
            ("v74_excess", "v72_pixel"),
            ("v75_fused", "v75_flat"),
            ("v75_cf", "v75_fused"),
            ("v75_fused", "v73_multi"),
        ]:
            diff.append(dict(dataset=dataset, **delta(valid, key, base)))
    v7.writecsv(out / "metrics.csv", stats)
    v7.writecsv(out / "paired.csv", diff)
    return stats


def grouping(out, cpu, grouped):
    truth = labels()
    records = []
    for ds in ("scifig125", "aegis120"):
        for k in SCORES:
            matched = []
            for x, y in zip(cpu, grouped, strict=True):
                if x["sha256"] != y["sha256"]:
                    raise ValueError("mismatch")
                dataset, label = truth[x["sha256"]]
                if ds == dataset and not y["invalid_pools"]:
                    matched.append(
                        dict(truth=label, cpu=x["fusion"]["scores"][k], grouped=y["fusion"]["scores"][k])
                    )
            records.append(dict(dataset=ds, metric=k, **delta(matched, "grouped", "cpu")))
    v7.writecsv(out / "grouping_delta.csv", records)

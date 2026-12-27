"""Recompute the frozen 245-image candidate set into a new directory."""

from run import KINDS, baseline, read, save, writecsv
from consistency.objects import digest, propose, read_image
import argparse
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help="reuse previously generated object proposals")
    parser.add_argument("--cache", type=Path, help="optional OCR cache")
    args = parser.parse_args()
    root = args.out
    if (root / "inputs.json").exists() or (root / "prepared").exists():
        raise FileExistsError("请选择新的输出目录")
    manifest = []
    table = []
    stats = {}
    for name, n in [("scifig125", 125), ("aegis120", 120)]:
        files = sorted(
            p for p in (args.inputs / name).iterdir() if p.is_file() and not p.name.startswith(".")
        )
        if len(files) != n:
            raise ValueError(f"{name} 需要 {n} 张图")
        for i, path in enumerate(files):
            key = name + "/" + path.name
            doc = read(args.raw / (key + ".json")) if args.raw else propose(path, args.cache)
            if doc["sha256"] != digest(path):
                raise ValueError(key)
            baseline(doc, read_image(path))
            dest = root / "prepared" / (key + ".json")
            save(dest, doc)
            manifest.append(dict(file=key, sha256=doc["sha256"], candidate_sha256=digest(dest)))
            pools = doc["pools"]
            row = dict(file=key, sha256=doc["sha256"], selected_jobs=sum(p["selected"] for p in pools))
            for kind in KINDS:
                groups = [p for p in pools if p["kind"] == kind]
                row[kind] = len(groups)
                row[kind + "_four_plus"] = sum(len(p["items"]) >= 4 for p in groups)
            old = [
                p["before"]["summary"]["median_distance"]
                for p in pools
                if p["kind"] == "glyph" and len(p["items"]) >= 4
            ]
            row["glyph_direct_four_plus"] = median(old) if old else ""
            table.append(row)
            if (i + 1) % 20 == 0:
                print(name, i + 1, flush=True)
        rows = table[-n:]
        stats[name] = dict(
            total=n,
            images_with_candidates={k: sum(r[k] > 0 for r in rows) for k in KINDS},
            images_four_plus={k: sum(r[k + "_four_plus"] > 0 for r in rows) for k in KINDS},
            geom_without_glyph=sum(r["glyph"] == 0 and r["selected_jobs"] > 0 for r in rows),
            without_any=sum(r["selected_jobs"] == 0 for r in rows),
            selected_jobs=sum(r["selected_jobs"] for r in rows),
        )
    if len(set(r["sha256"] for r in manifest)) != 245:
        raise ValueError("重复图像")
    save(root / "inputs.json", manifest)
    writecsv(root / "cpu_summary.csv", table)
    save(root / "cpu_metrics.json", stats)
    print(stats)


if __name__ == "__main__":
    main()

"""Independent V6-A experiment. Never changes V5-C reports or decisions."""
import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, __version__ as pil_version

from science_image import dino_probe as probe
from science_image.probe_metrics import paired_auc, summarize

INDEX_SHA = "be9ee084d1fced420b836992d93e8520a0e7c80be63adac9f28a7f0da65e0643"
LABELS = {"Entire Forgery": "ai_generated", "Partial Forgery": "partial_ai",
          "No Forgery": "real"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pilot(archive):
    data = archive.read("index.jsonl")
    if sha(data) != INDEX_SHA:
        raise ValueError("AEGIS_V4.zip index mismatch")
    rows = []
    for r in map(json.loads, data.splitlines()):
        if "pilot" in r:
            rows.append(dict(id=str(r["id"]), image="images/" + r["image"],
                             truth=LABELS[r["ground_truth"]], category=r["category"],
                             source_id=r["image_name"], with_text=r["with_text"],
                             sha256=r["sha256"]))
    if Counter(r["truth"] for r in rows) != dict.fromkeys(LABELS.values(), 40):
        raise ValueError("expected AEGIS pilot 40/40/40")
    return sorted(rows, key=lambda r: r["image"])


def manifest(path):
    """User CSV or the merged SciFigDetect summary, including failed VLM rows."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = []
        for r in csv.DictReader(handle):
            if r["truth"] not in LABELS.values():
                raise ValueError("invalid truth for " + r["image"])
            rows.append(dict(id=r.get("id") or r["image"], image=r["image"],
                             truth=r["truth"], category=r.get("category") or None,
                             sha256=r.get("image_sha256") or r.get("sha256") or None))
    return rows


def image_bytes(source, row):
    name = row["image"]
    if isinstance(source, zipfile.ZipFile):
        matches = [p for p in source.namelist() if p == name or p.endswith("/" + name)]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one archive member for {name}")
        data = source.read(matches[0])
    else:
        path = (source / name).resolve()
        if not path.is_relative_to(source.resolve()):
            raise ValueError("image outside root")
        data = path.read_bytes()
    if row.get("sha256") and row["sha256"] != sha(data):
        raise ValueError("image hash mismatch: " + name)
    return data


def decode(data):
    with Image.open(io.BytesIO(data)) as src:
        im = ImageOps.exif_transpose(src).convert("RGBA")
        canvas = Image.new("RGB", im.size, "white")
        canvas.paste(im, mask=im.getchannel("A"))
        return canvas


def preflight(source, rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty dataset or duplicate IDs")
    seen = set()
    for r in rows:
        data = image_bytes(source, r)
        digest = sha(data)
        if digest in seen:
            raise ValueError("duplicate image bytes: " + r["image"])
        seen.add(digest)
        r["sha256"] = digest
        decode(data)


def attach_baseline(rows, path):
    """Join an optional historical coverage flag by content, only for evaluation."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        flags = {}
        for row in csv.DictReader(f):
            if row.get("status", "ok") != "ok":
                continue
            digest = row.get("sha256") or row.get("image_sha256")
            count = int(row["judge_eligible"])
            if not digest or digest in flags or count < 0:
                raise ValueError("invalid or duplicate historical result")
            flags[digest] = int(count > 0)
    if not flags or not set(flags).issubset({r["sha256"] for r in rows}):
        raise ValueError("historical results do not match this set")
    for r in rows:
        r["v5c_eligible"] = flags.get(r["sha256"])


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def evaluate(path, rows, is_pilot, thresholds):
    keys = ("id", "sha256", "truth", "category", "with_text",
            "v5c_eligible", "variant", "rigid", "warpad")
    with (path / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    report = {"metrics": summarize(rows, thresholds)}
    if is_pilot:
        report["paired_auc"] = paired_auc(rows)
    write_json(path / "metrics.json", report)
    return report


def run(args, source):
    rows = pilot(source) if args.aegis else manifest(args.manifest)
    preflight(source, rows)
    if args.baseline:
        attach_baseline(rows, args.baseline)
    print("Verified", len(rows), "unique images", flush=True)
    if args.check:
        return
    import torch
    import transformers

    if args.out.exists():
        raise FileExistsError(f"use a fresh output directory: {args.out}")
    encode, meta = probe.encoder(args.model, args.device, args.offline)
    if Path(args.model).is_dir():
        meta["files"] = {p.name: file_sha(p) for p in sorted(Path(args.model).iterdir())
                         if p.suffix == ".safetensors" or p.name == "config.json"}
    settings = dict(model=args.model, backbone=meta, variants=args.variants, grid=args.grid,
                    seed=args.seed, batch_pairs=args.batch_pairs, sigma=probe.SIGMA,
                    alpha=probe.ALPHA, patch=probe.PATCH, thresholds=args.thresholds,
                    versions=dict(python=sys.version, numpy=np.__version__, pillow=pil_version,
                                  torch=torch.__version__, transformers=transformers.__version__),
                    code={p.name: file_sha(p) for p in (Path(__file__), Path(probe.__file__),
                          Path(sys.modules[summarize.__module__].__file__))},
                    n=len(rows), dataset="AEGIS pilot" if args.aegis else "manifest")
    args.out.mkdir(parents=True)
    write_json(args.out / "settings.json", settings)
    write_json(args.out / "inputs.json", rows)
    for variant in args.variants:
        folder = args.out / variant
        folder.mkdir()
        results = []
        with (folder / "predictions.jsonl").open("x", encoding="utf-8") as log:
            for i, item in enumerate(rows, 1):
                image = probe.degrade(decode(image_bytes(source, item)), variant)
                scores = probe.measure(image, encode, grid=args.grid, seed=args.seed,
                                       batch_pairs=args.batch_pairs)
                output = dict(id=item["id"], sha256=item["sha256"], variant=variant, **scores)
                print(json.dumps(output, allow_nan=False), file=log, flush=True)
                results.append({**item, **output})
                if i == 1 or i % 10 == 0 or i == len(rows):
                    print(variant, i, "/", len(rows), flush=True)
        report = evaluate(folder, results, bool(args.aegis), args.thresholds)
        print(variant, report["metrics"]["all"], flush=True)
    write_json(args.out / "complete.json", dict(images=len(rows), variants=args.variants))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--aegis", type=Path, help="original AEGIS_V4.zip, pilot 120 only")
    group.add_argument("--manifest", type=Path, help="CSV with image,truth")
    parser.add_argument("--images", type=Path, help="image directory or ZIP for the CSV")
    parser.add_argument("--baseline", type=Path, help="optional CSV with sha256,judge_eligible")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="facebook/dinov2-large")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--check", action="store_true", help="verify all inputs without inference")
    parser.add_argument("--variants", nargs="+", choices=probe.VARIANTS, default=["original"])
    parser.add_argument("--grid", type=int, choices=(4, 6), default=4)
    parser.add_argument("--batch-pairs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    for method in ("rigid", "warpad"):
        parser.add_argument("--" + method + "-threshold", type=float)
    args = parser.parse_args()
    if bool(args.manifest) != bool(args.images):
        parser.error("use --manifest and --images together")
    if args.seed < 0 or args.batch_pairs < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("invalid seed, batch size or duplicate conditions")
    args.thresholds = {m: getattr(args, m + "_threshold") for m in ("rigid", "warpad")
                       if getattr(args, m + "_threshold") is not None}
    if not all(np.isfinite(t) for t in args.thresholds.values()):
        parser.error("expected finite thresholds")
    location = args.aegis or args.images
    archive = args.aegis or location.is_file()
    with (zipfile.ZipFile(location) if archive else nullcontext(location)) as source:
        run(args, source)


if __name__ == "__main__":
    main()

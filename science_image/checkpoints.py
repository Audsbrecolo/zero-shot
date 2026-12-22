"""Image-scoped JSON snapshots. Never deserialize executable model or Python objects."""

import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path


def save_report(report, path):
    with atomic_text(path) as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


@contextmanager
def atomic_text(path):
    """Commit one complete report or leave its previous contents intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as f:
            temporary = Path(f.name)
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def digest(obj):
    # Preserve insertion order. For example it affects tool-record selection and tie breaks.
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


@lru_cache(maxsize=1)
def code_hash():
    package = Path(__file__).resolve().parent
    files = [package.parent / "core" / "common.py", *sorted(package.rglob("*.py"))]
    return digest(
        [
            (
                f.relative_to(package.parent).as_posix(),
                hashlib.sha256(f.read_bytes()).hexdigest(),
            )
            for f in files
        ]
    )


def add_arguments(parser):
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="断点根目录，默认紧邻报告或放入 results/checkpoints",
    )
    parser.add_argument("--fresh", action="store_true", help="保留旧断点，重新检测")


def for_image(views, args, out):
    # Only the digest is persisted. In particular never log service URLs, credentials or local paths.
    skip = {
        "image",
        "folder",
        "out",
        "output_dir",
        "checkpoint_dir",
        "fresh",
        "show_evidence",
    }
    settings = {k: v for k, v in sorted(vars(args).items()) if k not in skip}
    if getattr(args, "policy", None)=="render_four":
        from .ocr_status import identity
        settings["ocr_runtime"] = identity()
    root = args.checkpoint_dir or (
        out.with_name(out.name + ".checkpoints") if out else Path("results/checkpoints")
    )
    return Checkpoints(root, views.info["sha256"], settings, fresh=args.fresh)


class Checkpoints:
    """One writer per image/config. Snapshots form a chain so a changed stage invalidates its suffix."""

    def __init__(self, root, image_sha, settings, *, fresh=False):
        self.image_sha = image_sha
        self.identity = digest([1, image_sha, settings, code_hash()])
        self.path = Path(root) / self.identity
        if fresh and self.path.exists():
            self.path.rename(
                self.path.with_name(f"{self.identity}.previous-{time.time_ns()}")
            )
        self.parent = self.identity
        self.attempts = {}
        self.notes = {}

    def _load(self, name, parent):
        try:
            doc = json.loads((self.path / (name + ".json")).read_text(encoding="utf-8"))
            checksum = doc.pop("_sha256")
            if (
                doc["_parent"] == parent
                and doc["_name"] == name
                and digest(doc) == checksum
            ):
                return doc, checksum
        except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
            pass
        return None, None

    def _save(self, name, parent, data):
        doc = dict(_parent=parent, _name=name, image_sha256=self.image_sha, **data)
        checksum = digest(doc)
        save_report(dict(doc, _sha256=checksum), self.path / (name + ".json"))
        return checksum

    def restore(self, name):
        doc, checksum = self._load(name, self.parent)
        if doc is not None:
            self.parent = checksum
            self.attempts.update(doc["attempts"])
            self.notes.update(doc["format_notes"])
        return doc

    def commit(self, name, **data):
        self.parent = self._save(
            name,
            self.parent,
            dict(data, attempts=self.attempts, format_notes=self.notes),
        )

    def request_key(self, stage, prompt, images, adapter_role, limit):
        # Partial stages may span multiple pages, blind reads or verification batches.
        pixels = [
            (im.mode, im.size, hashlib.sha256(im.tobytes()).hexdigest())
            for im in images
        ]
        return "calls/" + digest(
            [self.parent, stage, prompt, pixels, adapter_role, limit]
        )

    def cached(self, key):
        return self._load(key, self.parent)[0]

    def rejected(self, key, stage, attempt, reason, raw):
        # Never feed rejected content back as a validated response or checkpoint parent.
        name = f"rejected/{Path(key).name}-{attempt}-{time.time_ns()}"
        self._save(name, self.parent, dict(stage=stage, attempt=attempt, reason=reason, raw=raw))

    def accepted(self, key, stage, result):
        self._save(
            key,
            self.parent,
            {
                "stage": stage,
                "result": result,
                "attempts": self.attempts[stage],
                "note": self.notes.get(stage),
            },
        )

    def complete(self, report):
        self._save("final", self.identity, {"report": report})

    def completed(self):
        doc, _ = self._load("final", self.identity)
        return doc["report"] if doc else None

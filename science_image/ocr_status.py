"""Cache identity for the OCR executable used by render_four."""

from functools import lru_cache
from shutil import which
import os
import subprocess


@lru_cache(maxsize=1)
def identity():
    path = which("tesseract")
    if not path:
        return dict(status="missing")
    try:
        proc = subprocess.run([path, "--list-langs"], capture_output=True, text=True, timeout=15)
        version = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return dict(status="unavailable")
    return dict(
        status="ready" if proc.returncode == 0 and "eng" in proc.stdout.split() else "no_eng",
        executable=path,
        prefix=os.getenv("TESSDATA_PREFIX"),
        version=version.stdout.splitlines()[:1],
    )

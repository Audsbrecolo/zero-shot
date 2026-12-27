"""Regenerate the fixed template images from system fonts. No font file is distributed."""

from pathlib import Path
import hashlib, json
from PIL import Image, ImageFont, ImageDraw
import numpy as np

ROOT = Path(__file__).resolve().parent
FACES = (
    "DejaVuSans.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSerif.ttf",
    "DejaVuSerif-Bold.ttf",
    "LiberationSans-Regular.ttf",
    "LiberationSans-Bold.ttf",
    "LiberationSerif-Regular.ttf",
    "LiberationSerif-Bold.ttf",
)


def bake(folder, out):
    shapes = {}
    meta = {}
    chars = sorted(
        {
            p["family"]
            for file in (ROOT.parent / "v7/prepared").glob("*/*.json")
            for p in json.loads(file.read_text())["pools"]
            if p["selected"] and p["kind"] == "glyph"
        }
    )
    for name in FACES:
        path = sorted(folder.rglob(name))[0]
        meta[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        face = ImageFont.truetype(str(path), 160)
        for ch in chars:
            im = Image.new("L", (320, 320))
            ImageDraw.Draw(im).text((160, 160), ch, font=face, fill=255, anchor="mm")
            shapes[ch + "-" + name] = np.asarray(im.crop(im.getbbox()))
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "templates.npz", **shapes)
    (out / "font_sources.json").write_text(json.dumps(meta, indent=2))
    print("font templates", len(shapes))


if __name__ == "__main__":
    import sys

    bake(Path(sys.argv[1]), Path(sys.argv[2]))

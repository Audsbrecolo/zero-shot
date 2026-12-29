"""Image-local probes. All coordinates originate in the program, never in model text."""
from statistics import mean

METRICS = {"repeat": "repeat_score_x1000", "edge": "edge_std"}


def boxes(views):
    # Non-exhaustive, original-resolution samples. Only one vote per feature family.
    seen = set()
    for side in (128, 256, 512):
        for i in range(1, 5):
            x, y, r, b = views.boxes[f"Z{i}"][0]
            width, height = views.image.size
            w, h = min(side, width), min(side, height)
            left = min(width-w, max(0, (x+r-w)//2))
            top = min(height-h, max(0, (y+b-h)//2))
            box = (left, top, left+w, top+h)
            if box in seen or (w, h) == (width, height):
                continue
            seen.add(box)
            yield f"Z{i}", list(box)


def texture(image):
    """JPEG grid and high-frequency diagnostics, never a standalone source vote."""
    import numpy as np
    import cv2
    a = np.asarray(image.convert("L"), dtype=np.float32)
    profiles = []
    for axis in (0, 1):
        d = np.abs(np.diff(a, axis=axis)).mean(axis=1-axis)
        if len(d) >= 24:
            phases = [float(d[i::8].mean()) for i in range(8)]
            profiles.append(dict(phase=int(np.argmax(phases)), peaks=phases,
                                 ratio=max(phases)/(mean(phases)+1e-6)))
    return dict(grid=profiles, laplacian_std=float(cv2.Laplacian(a, cv2.CV_32F).std()),
                mean=float(a.mean()), std=float(a.std()))


def measure(image):
    from .. import rendering, instruments
    data = rendering.measure(image)
    out = {}
    for kind, metric in METRICS.items():
        score, rule = instruments.contrast(data, data["controls"], metric)
        out[kind] = dict(kind=kind, metric=metric, score=score, rule=rule, native=data[metric],
                         controls={k: v[metric] for k, v in data["controls"].items()})
    return out


def scan(views):
    samples = []
    for zone, box in boxes(views):
        patch = views.image.crop(box)
        samples.append(dict(zone=zone, box=box, measures=measure(patch), texture=texture(patch)))
    return samples


def ledger(views, seeds, samples):
    facts = {}
    for e in seeds:
        n = e.get("numeric", {})
        if n.get("kind") not in (*METRICS, "bar_count", "empty_tip", "empty_ring"):
            continue
        facts[e["id"]] = dict(id=e["id"], scope="whole", boxes=e["comparison_boxes"],
                               numeric=n, origin=e.get("origin_fact"), finding=e["finding"][:280])
    for i, patch in enumerate(samples, 1):
        for kind, n in patch["measures"].items():
            key = "L%d_%s" % (i, kind)
            facts[key] = dict(id=key, scope=patch["zone"], boxes=[patch["box"]],
                              numeric=n, patch=i-1, finding="同图局部复测")
    if not facts:
        facts["W"] = dict(id="W", scope="whole", boxes=[list(views.boxes["ALL"][0])],
                          numeric=dict(kind="context", score=None), finding="无有效方向测量")
    return facts


def target_image(views, fact):
    return views.image if fact["scope"] == "whole" else views.image.crop(fact["boxes"][0])


def pictures(views, fact):
    from ..views import thumbnail
    crops = []
    for x, y, r, b in fact["boxes"][:2]:
        margin = 12
        crop = views.image.crop((max(0,x-margin), max(0,y-margin),
                                 min(views.image.width,r+margin), min(views.image.height,b+margin)))
        crops.append(thumbnail(crop, 448))
    return [views.overview, *crops]


def peer(samples, fact):
    if "patch" not in fact:
        return None
    p = samples[fact["patch"]]
    def match(x):
        a, b, c, d = x["box"]
        u, v, r, s = p["box"]
        return ((c-a, d-b) == (r-u, s-v) and
                (c <= u or r <= a or d <= v or s <= b))
    def distance(x):
        return sum(abs(x["texture"][k]-p["texture"][k]) for k in ("mean","std"))
    return min((x for x in samples if match(x)), key=distance, default=None)


def investigate(role, views, fact, samples):
    from ..purification import active_tools
    from ..views import thumbnail
    n, images = fact["numeric"], pictures(views, fact)
    kind = n["kind"]
    if role == "render" and kind in METRICS:
        threshold = 144 if kind == "repeat" else 24
        test = active_tools.render_test(target_image(views, fact), kind, threshold, n)
        return dict(threshold=threshold, **test), images
    if role == "logic" and kind == "bar_count":
        return active_tools.bar_test(views.image, 14, n, fact["boxes"][0]), images
    if role == "logic":
        from ..probes import facts
        for i, source in enumerate(facts(views.info["probes"], "connections"), 1):
            if fact.get("origin") == f"connections.0.probe.{i}":
                return active_tools.geometry(views.image, kind, 195, source), images
        return dict(status="context", words=views.info["text_edge_measurement"].get("words", [])[:12]), images
    if role == "post":
        return dict(status="diagnostic", jpeg90=n.get("controls", {}).get("jpeg90"),
                    zones=[dict(box=p["box"], grid=[g["ratio"] for g in p["texture"]["grid"]],
                                sharpness=p["texture"]["laplacian_std"]) for p in samples]), images
    other = peer(samples, fact)
    if other:
        images.append(thumbnail(views.image.crop(other["box"]), 448))
        return dict(status="paired", target=samples[fact["patch"]]["texture"],
                    peer_box=other["box"], peer_texture=other["texture"],
                    peer_reading=other["measures"][kind]), images
    return dict(status="inconclusive"), images


def perturb(image, operation):
    from PIL import Image, ImageFilter
    import io
    if operation == "jpeg":
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=85)
        buf.seek(0)
        with Image.open(buf) as im:
            return im.convert("RGB")
    if operation == "resize":
        w, h = image.size
        return image.resize((max(8,round(w*.8)),max(8,round(h*.8))), Image.Resampling.LANCZOS)
    if operation == "blur":
        return image.filter(ImageFilter.GaussianBlur(.7))
    raise ValueError("未知干预")


def challenge(views, fact, samples, operation):
    """Measure same signal under a specified intervention, with a disjoint peer if possible."""
    from ..views import thumbnail
    from ..purification import active_tools
    n = fact["numeric"]
    kind = n["kind"]
    if kind == "bar_count":
        proof = active_tools.bar_test(views.image, 18, n, fact["boxes"][0])
        return proof, pictures(views, fact)
    if kind not in METRICS:
        raise ValueError("缺少支持的干预指标")
    target = target_image(views, fact)
    after = perturb(target, operation)
    test = measure(after)[kind]
    proof = dict(before=n, after=test, status=active_tools.render_status(n["score"], test["score"]))
    images = [views.overview, thumbnail(target, 512), thumbnail(after, 512)]
    other = peer(samples, fact)
    if other:
        control = views.image.crop(other["box"])
        treated = perturb(control, operation)
        images.extend([thumbnail(control,384), thumbnail(treated,384)])
        proof["control"] = dict(box=other["box"], before=other["measures"][kind],
                                after=measure(treated)[kind])
    return proof, images

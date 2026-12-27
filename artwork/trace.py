import argparse
import json

import cv2
import numpy as np
from PIL import Image

LAYERS = ("silk", "mask")
CLEARANCE_MM = {"silk": 0.15, "mask": 0.2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--scale", type=float, required=True, help="mm per image pixel")
    ap.add_argument("--origin", type=float, nargs=2, help="board mm of image pixel (0,0)")
    ap.add_argument("--center", type=float, nargs=2, help="board mm for the centre of the drawing")
    ap.add_argument("--mirror", action="store_true", help="back side: flip left-right")
    ap.add_argument("--keepout", help="json of pads/vias to keep clear of")
    ap.add_argument("--to-mask", help="json list of [x, y] image pixels: the white strokes they touch become mask")
    ap.add_argument("--move", type=float, nargs=6, action="append", default=[],
                    metavar=("PX0", "PY0", "PX1", "PY1", "DX_MM", "DY_MM"),
                    help="shift the image pixels inside a box by a distance on the board")
    a = ap.parse_args()

    rgba = np.array(Image.open(a.src).convert("RGBA"))
    for px0, py0, px1, py1, dx, dy in a.move:
        rgba = move(rgba, int(px0), int(py0), int(px1), int(py1), round(dx / a.scale), round(dy / a.scale))
    if a.to_mask:
        rgba = white_to_mask(rgba, json.load(open(a.to_mask)))
    opaque = rgba[..., 3] >= 128
    sx = -1 if a.mirror else 1
    if a.center:
        ys, xs = np.nonzero(opaque)
        ox = a.center[0] - sx * a.scale * (xs.min() + xs.max() + 1) / 2
        oy = a.center[1] - a.scale * (ys.min() + ys.max() + 1) / 2
    else:
        ox, oy = a.origin

    def to_px(x, y):
        return sx * (x - ox) / a.scale, (y - oy) / a.scale

    keepout = json.load(open(a.keepout)) if a.keepout else []
    out = {}
    white = rgba[..., 2] >= 128
    for name in LAYERS:
        m = (opaque & (white if name == "silk" else ~white)).astype(np.uint8) * 255
        for k in keepout:
            erase(m, k, CLEARANCE_MM[name], to_px, a.scale)
        out[name] = [
            {"outline": [to_mm(p, ox, oy, sx, a.scale) for p in outline],
             "holes": [[to_mm(p, ox, oy, sx, a.scale) for p in h] for h in holes]}
            for outline, holes in contours(m)
        ]
    json.dump({"scale": a.scale, "origin": [ox, oy], "mirror": a.mirror, "layers": out}, open(a.dst, "w"))


def white_to_mask(rgba, seeds):
    white = ((rgba[..., 3] >= 128) & (rgba[..., 2] >= 128)).astype(np.uint8)
    _, labels = cv2.connectedComponents(white)
    picked = np.isin(labels, [labels[y, x] for x, y in seeds if labels[y, x]])
    out = rgba.copy()
    out[picked, :3] = (255, 163, 0)
    return out


def move(rgba, x0, y0, x1, y1, dx, dy):
    region = rgba[y0:y1, x0:x1].copy()
    out = rgba.copy()
    out[y0:y1, x0:x1] = 0
    h, w = out.shape[:2]
    tx0, ty0 = max(x0 + dx, 0), max(y0 + dy, 0)
    tx1, ty1 = min(x1 + dx, w), min(y1 + dy, h)
    src = region[ty0 - (y0 + dy):ty1 - (y0 + dy), tx0 - (x0 + dx):tx1 - (x0 + dx)]
    dst = out[ty0:ty1, tx0:tx1]
    np.copyto(dst, src, where=src[..., 3:4] >= 128)
    return out


def erase(m, k, clearance, to_px, scale):
    xa, ya = to_px(k["x0"] - clearance, k["y0"] - clearance)
    xb, yb = to_px(k["x1"] + clearance, k["y1"] + clearance)
    x0, x1 = sorted((xa, xb))
    y0, y1 = sorted((ya, yb))
    w, h = x1 - x0, y1 - y0
    if k["round"] == 1:
        cv2.ellipse(m, (round((x0 + x1) / 2), round((y0 + y1) / 2)), (round(w / 2) + 1, round(h / 2) + 1), 0, 0, 360, 0, -1)
    elif k["round"] == 3:
        r = min(w, h) / 2
        cv2.rectangle(m, (round(x0 + (r if w > h else 0)), round(y0 + (r if h > w else 0))),
                      (round(x1 - (r if w > h else 0)), round(y1 - (r if h > w else 0))), 0, -1)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y1 - r)):
            cv2.circle(m, (round(cx), round(cy)), round(r) + 1, 0, -1)
    else:
        cv2.rectangle(m, (round(x0), round(y0)), (round(x1), round(y1)), 0, -1)


def contours(m):
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return
    for i, c in enumerate(cs):
        if hier[0][i][3] != -1 or cv2.contourArea(c) < 6:
            continue
        holes, j = [], hier[0][i][2]
        while j != -1:
            if cv2.contourArea(cs[j]) >= 6:
                holes.append(simplify(cs[j]))
            j = hier[0][j][0]
        outline = simplify(c)
        if len(outline) >= 3:
            yield outline, holes


def simplify(c):
    return cv2.approxPolyDP(c, 0.7, True).reshape(-1, 2).tolist()


def to_mm(p, ox, oy, sx, scale):
    return [round(ox + sx * p[0] * scale, 4), round(oy + p[1] * scale, 4)]


if __name__ == "__main__":
    main()

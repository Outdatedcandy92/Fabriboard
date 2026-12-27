import argparse
import json

import numpy as np
from shapely.affinity import translate
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

LAYER = {"front": 3, "back": 34}
EDGE = box(171.298, 61.697, 189.382, 87.401).buffer(-0.3)


def blockers(cu, side, clearance):
    shapes = []
    for t in cu["tracks"]:
        if t["layer"] == LAYER[side] and t["net"] != "GND":
            shapes.append(LineString([(t["x0"], t["y0"]), (t["x1"], t["y1"])]).buffer(t["w"] / 2))
    for v in cu["vias"]:
        shapes.append(Point(v["x"], v["y"]).buffer(v["d"] / 2))
    for p in cu["pads"]:
        if p["F" if side == "front" else "B"]:
            shapes.append(box(p["x0"], p["y0"], p["x1"], p["y1"]))
    return unary_union(shapes).buffer(clearance)


def nudge(poly, blk, max_move):
    step = 0.05
    r = np.arange(-max_move, max_move + 1e-9, step)
    offsets = sorted(((dx, dy) for dx in r for dy in r if dx * dx + dy * dy <= max_move ** 2 + 1e-9),
                     key=lambda o: o[0] ** 2 + o[1] ** 2)
    for dx, dy in offsets:
        moved = translate(poly, dx, dy)
        if not blk.intersects(moved) and EDGE.contains(moved):
            return moved, (dx, dy)
    return None, None


def to_json(geom, min_area):
    geoms = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    return [{"outline": [[round(x, 4), round(y, 4)] for x, y in g.exterior.coords[:-1]],
             "holes": [[[round(x, 4), round(y, 4)] for x, y in h.coords[:-1]] for h in g.interiors]}
            for g in geoms if g.geom_type == "Polygon" and g.area >= min_area]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("copper")
    ap.add_argument("side", choices=LAYER)
    ap.add_argument("--clearance", type=float, default=0.15)
    ap.add_argument("--max-move", type=float, default=0.5)
    ap.add_argument("--fixed-box", type=float, nargs=4, help="pieces inside this box are never moved, only trimmed")
    ap.add_argument("--silk-box", type=float, nargs=4, help="mask pieces inside this box become silkscreen instead")
    a = ap.parse_args()

    art = json.load(open(a.art))
    cu = json.load(open(a.copper))
    blk_geom = blockers(cu, a.side, a.clearance)
    blk = prep(blk_geom)
    fixed = box(*a.fixed_box) if a.fixed_box else None
    silk_box = box(*a.silk_box) if a.silk_box else None
    out, moved, trimmed, to_silk = [], 0, 0, 0
    for p in art["layers"]["mask"]:
        poly = Polygon(p["outline"], p["holes"]).buffer(0)
        if silk_box is not None and silk_box.contains(poly):
            art["layers"]["silk"].append(p)
            to_silk += 1
            continue
        if blk.intersects(poly):
            nudged = None if fixed is not None and fixed.contains(poly) else nudge(poly, blk, a.max_move)[0]
            if nudged is not None:
                poly, moved = nudged, moved + 1
            else:
                poly = poly.difference(blk_geom).buffer(-0.04).buffer(0.04)
                trimmed += 1
        out += to_json(poly, 0.003)
    art["layers"]["mask"] = out
    json.dump(art, open(a.art, "w"))
    print(f"{a.side}: moved {moved}, trimmed {trimmed}, to silk {to_silk}, mask pieces {len(out)}")


if __name__ == "__main__":
    main()

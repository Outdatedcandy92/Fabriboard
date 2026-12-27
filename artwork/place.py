import json
import os

from kipy.board_types import BoardPolygon, Zone
from kipy.proto.board.board_types_pb2 import IslandRemovalMode
from kipy.proto.common.types import KIID
from kipy.geometry import PolygonWithHoles, PolyLine, PolyLineNode, Vector2
from kipy.util.units import from_mm

ART_DIR = os.path.dirname(os.path.abspath(__file__))
SIDES = {
    "front": {"silk": "F.SilkS", "mask": "F.Mask"},
    "back": {"silk": "B.SilkS", "mask": "B.Mask"},
}


def place_art(board, layer, side, gold=False, gold_net=None):
    remove_art(board, side)
    with open(os.path.join(ART_DIR, f"{side}.json")) as f:
        art = json.load(f)

    def line(points):
        pl = PolyLine()
        for x, y in points:
            pl.append(PolyLineNode.from_xy(from_mm(x), from_mm(y)))
        pl.closed = True
        return pl

    shapes = []
    for kind, polys in art["layers"].items():
        for p in polys:
            shape = BoardPolygon()
            shape.layer = layer(SIDES[side][kind])
            pwh = PolygonWithHoles()
            pwh.outline = line(p["outline"])
            for h in p["holes"]:
                pwh.add_hole(line(h))
            shape.polygons.append(pwh)
            shape.attributes.fill.filled = True
            shape.attributes.stroke.width = 0
            shapes.append(shape)
            if gold and kind == "mask":
                shapes.append(gold_zone(layer, side, pwh, gold_net))
    created = board.create_items(shapes)
    with open(ids_path(side), "w") as f:
        json.dump([c.id.value for c in created], f)
    return len(created)


def gold_zone(layer, side, pwh, net):
    zone = Zone()
    if net is not None:
        zone.net = net
    zone.priority = 1
    zone.name = f"Art gold {side}"
    zone.layers = [layer("F.Cu" if side == "front" else "B.Cu")]
    zone.outline = pwh
    zone.min_thickness = from_mm(0.1)
    zone.clearance = from_mm(0.15)
    zone.island_mode = IslandRemovalMode.IRM_NEVER
    return zone


def remove_art(board, side):
    if not os.path.exists(ids_path(side)):
        return
    with open(ids_path(side)) as f:
        ids = json.load(f)
    board.remove_items_by_id([KIID(value=i) for i in ids])


def ids_path(side):
    return os.path.join(ART_DIR, f"{side}_ids.json")

"""
In-simulator Inspect for one asset: load it into an iTHOR kitchen, put it on a counter, bring the
default agent within reach, pick it up, play the canonical inspect poses (embodied/inspect_poses.json)
with RotateHeldObject, and save the agent's own frames as a contact sheet. The offline equivalent
(clean white background) is embodied/inspect_views.py.

Usage (from nvrd/, see thor_env.sh-style env vars in the run command):
    venv_thor/bin/python embodied/thor/inspect_in_thor.py pump [--scene FloorPlan1]
Output: embodied/assets/<id>/thor/{scene_view.png, held_view.png, inspect_sheet_thor.png, log.json}
"""
import argparse
import json
import math
import os

from PIL import Image, ImageDraw, ImageFont
from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # embodied/
TILE, COLS, LABEL_H = 384, 5, 30
RENDER = 768      # agent camera resolution; inspect tiles are crops of it around the object
CROP_PAD = 1.6    # crop side = this x the object's mask bounding box (keeps the room around it)


def project_bbox(ev, gid, fov_deg=90.0):
    """Screen-space (x0, y0, x1, y1) of the object's world bounding box in the agent's camera, or
    None if it is behind the camera. Needed because THOR's instance segmentation doesn't include
    runtime (imported) assets. Unity camera: yaw about +y (clockwise from +z), horizon = pitch
    down in degrees, vertical fov given, square frame."""
    import numpy as np
    md = ev.metadata
    o = next((o for o in md["objects"] if o["objectId"] == gid), None)
    if o is None:
        return None
    corners = np.array(o["axisAlignedBoundingBox"]["cornerPoints"], dtype=float)
    cam = np.array([md["cameraPosition"][k] for k in "xyz"])
    yaw, pitch = math.radians(md["agent"]["rotation"]["y"]), math.radians(md["agent"]["cameraHorizon"])
    fwd = np.array([math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
    up = np.array([math.sin(yaw) * math.sin(pitch), math.cos(pitch), math.cos(yaw) * math.sin(pitch)])
    right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    d = corners - cam
    z = d @ fwd
    if (z <= 0.05).any():
        return None
    h, w = ev.frame.shape[:2]
    f = (h / 2) / math.tan(math.radians(fov_deg) / 2)
    u = w / 2 + (d @ right) / z * f
    v = h / 2 - (d @ up) / z * f
    return float(u.min()), float(v.min()), float(u.max()), float(v.max())


def crop_around(frame, box, pad=CROP_PAD):
    """Square crop centred on a screen-space box, resized to TILE (keeps the room around it)."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = int(min(max(max(x1 - x0, y1 - y0) * pad, 96), min(frame.shape[:2])))
    left = int(min(max(cx - side / 2, 0), frame.shape[1] - side))
    top = int(min(max(cy - side / 2, 0), frame.shape[0] - side))
    return Image.fromarray(frame[top:top + side, left:left + side]).resize((TILE, TILE), Image.LANCZOS)


def declutter(house: dict, keep_items) -> dict:
    """Remove the house's small items (the 'children' placed on or in furniture), keeping only the
    first instance of each type in keep_items (e.g. Fork, Lettuce, Kettle). keep_items=None keeps all.
    Furniture, walls and paintings stay."""
    if keep_items is None:
        return house
    house = dict(house)
    seen, objs = set(), []
    for o in house["objects"]:
        o = dict(o)
        kids = []
        for ch in o.get("children", []):
            t = ch["id"].split("|")[0]
            if t in keep_items and t not in seen:
                seen.add(t)
                kids.append(ch)
        o["children"] = kids
        objs.append(o)
    house["objects"] = objs
    return house


def ok(ev, what, log):
    good = ev.metadata["lastActionSuccess"]
    log.append({"step": what, "success": good, "error": ev.metadata.get("errorMessage", "")})
    print(f"{what}: {'ok' if good else 'FAILED -- ' + ev.metadata.get('errorMessage', '')}", flush=True)
    return good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object_id")
    ap.add_argument("--house", type=int, default=0, help="first ProcTHOR-10k train house to try")
    ap.add_argument("--keep_items", default="Fork,Lettuce,Kettle",
                    help="comma-separated small-item types to keep (first of each); 'all' keeps the house as is")
    args = ap.parse_args()
    out = os.path.join(ROOT, "assets", args.object_id, "thor")
    keep = None if args.keep_items == "all" else set(args.keep_items.split(","))
    with open(os.path.join(out, f"{args.object_id}.json")) as f:
        asset = json.load(f)
    poses = json.load(open(os.path.join(ROOT, "inspect_poses.json")))["poses"]
    log = []

    # The default ai2thor 5.0 build has no CreateRuntimeAsset; objathor pins a build that does, and
    # runtime assets only work in the "Procedural" (ProcTHOR) scene, not the fixed FloorPlans.
    import prior
    from objathor.constants import THOR_COMMIT_ID
    houses = prior.load_dataset("procthor-10k")["train"]
    c = Controller(commit_id=THOR_COMMIT_ID, platform=CloudRendering, scene="Procedural", width=RENDER, height=RENDER,
                   fieldOfView=90, gpu_device=int(os.environ.get("THOR_GPU", "0")), server_timeout=300, visibilityDistance=2.5)
    if not ok(c.step(action="CreateRuntimeAsset", asset=asset), "CreateRuntimeAsset", log):
        return finish(c, out, log)

    SURFACES = ("CounterTop", "DiningTable", "SideTable", "CoffeeTable", "Desk")
    for hi in range(args.house, args.house + 50):  # first house with a usable surface
        house = declutter(houses[hi], keep)
        if not ok(c.step(action="CreateHouse", house=house), f"CreateHouse {hi}", log):
            continue
        surf = [o for o in c.last_event.metadata["objects"] if o["objectType"] in SURFACES]
        if surf:
            break
    top = sorted(surf, key=lambda o: SURFACES.index(o["objectType"]))[0]
    bb = top["axisAlignedBoundingBox"]
    # The asset's origin is its bounding-box centre (glb_to_thor.py), so lift it by half its height.
    half_h = asset.get("halfExtents", {}).get("y", 0.1)
    pos = dict(x=bb["center"]["x"], y=bb["center"]["y"] + bb["size"]["y"] / 2 + half_h + 0.02, z=bb["center"]["z"])
    gid = f"{args.object_id}_0"
    house = dict(house)
    house["objects"] = list(house["objects"]) + [{
        "assetId": args.object_id, "id": gid, "kinematic": False, "position": pos,
        "rotation": dict(x=0, y=0, z=0), "layer": "Procedural2", "material": None}]
    if not ok(c.step(action="CreateHouse", house=house), f"CreateHouse {hi} + {gid} on {top['objectType']}", log):
        return finish(c, out, log)
    log.append({"house_index": hi, "surface": top["objectId"], "spawn_position": pos})
    for _ in range(30):
        c.step(action="AdvancePhysicsStep", timeStep=0.02)

    ev = c.step(action="GetInteractablePoses", objectId=gid, horizons=[0, 30], standings=[True])
    poses_ok = ev.metadata["actionReturn"] or []
    log.append({"step": "GetInteractablePoses", "n": len(poses_ok)})
    if not poses_ok:
        print("no interactable poses", flush=True)
        return finish(c, out, log)
    def on_screen(ev):
        b = project_bbox(ev, gid)
        if b is None:
            return 0.0
        n = ev.frame.shape[0]
        inside = b[0] >= 0 and b[1] >= 0 and b[2] <= n and b[3] <= n
        return (b[2] - b[0]) * (b[3] - b[1]) if inside else 0.0
    # Start pose: of the reachable poses where THOR's own occlusion test says the object is visible,
    # the one where it appears largest on screen (closest, unobstructed view). Taking the first
    # visible pose gave a distant view where it was hard to make out.
    best, best_area = None, 0.0
    for p in poses_ok[:120]:
        ev = c.step(action="TeleportFull", position=dict(x=p["x"], y=p["y"], z=p["z"]),
                    rotation=dict(x=0, y=p["rotation"], z=0), horizon=p["horizon"], standing=p["standing"])
        o = next((o for o in ev.metadata["objects"] if o["objectId"] == gid), None)
        area = on_screen(ev) if ev.metadata["lastActionSuccess"] and o and o["visible"] else 0.0
        if area > best_area:
            best, best_area = p, area
    if best is not None:
        p = best
        c.step(action="TeleportFull", position=dict(x=p["x"], y=p["y"], z=p["z"]),
               rotation=dict(x=0, y=p["rotation"], z=0), horizon=p["horizon"], standing=p["standing"])
    if best is None:
        print("object not visible from any of the first 120 reachable poses", flush=True)
        return finish(c, out, log)
    p = best
    log.append({"pickup_pose": p, "object_bbox_px_in_scene_view": on_screen(c.last_event)})
    Image.fromarray(c.last_event.frame).resize((TILE, TILE), Image.LANCZOS).save(os.path.join(out, "scene_view.png"))

    if not ok(c.step(action="PickupObject", objectId=gid, forceAction=True), "PickupObject", log):
        return finish(c, out, log)
    # The default hand holds objects ~1 m out and below centre. Moving the held object (MoveHeldObject)
    # makes THOR refuse RotateHeldObject afterwards, and zooming crops it unevenly, so each inspect
    # frame is a square crop around the object's projected bounding box instead (project_bbox + crop_around).
    Image.fromarray(c.last_event.frame).resize((TILE, TILE), Image.LANCZOS).save(os.path.join(out, "held_view.png"))

    rows = math.ceil(len(poses) / COLS)
    sheet = Image.new("RGB", (COLS * TILE, rows * (TILE + LABEL_H)), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for i, pose in enumerate(poses):
        # Unity is left-handed and the held object's forward faces the agent, so the same view as
        # inspect_views.py's yaw needs THOR yaw = 180 - yaw (matched against the offline sheet).
        ev = c.step(action="RotateHeldObject", rotation=dict(x=pose["pitch"], y=180 - pose["yaw"], z=0))
        ok(ev, f"RotateHeldObject {pose['name']}", log)
        x, y = (i % COLS) * TILE, (i // COLS) * (TILE + LABEL_H)
        box = project_bbox(ev, gid)
        tile = crop_around(ev.frame, box) if box else Image.fromarray(ev.frame).resize((TILE, TILE))
        sheet.paste(tile, (x, y + LABEL_H))
        draw.text((x + 10, y + 5), f"{i + 1}. {pose['name']}", fill=(40, 48, 58), font=font)
    sheet.save(os.path.join(out, "inspect_sheet_thor.png"))
    finish(c, out, log)


def finish(c, out, log):
    with open(os.path.join(out, "log.json"), "w") as f:
        json.dump(log, f, indent=2)
    c.stop()


if __name__ == "__main__":
    main()

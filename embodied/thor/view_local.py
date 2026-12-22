"""
Walk around a ProcTHOR kitchen containing our novel objects, in a local AI2-THOR window.

Runs on macOS only: the AI2-THOR build that can import our objects (objathor's pinned commit) is
published for macOS (Intel, runs under Rosetta 2 on Apple Silicon) and headless Linux, not for
desktop Linux or Windows.

Setup (once):
    softwareupdate --install-rosetta            # Apple Silicon Macs only
    python3.10 -m venv thor-env && source thor-env/bin/activate
    pip install ai2thor==5.0.0 prior
Run (from the unpacked bundle):
    python -i view_local.py --smoke          # first: just open a built-in kitchen (checks Unity/Rosetta)
    python -i view_local.py assets/pump_air [assets/<other> ...] [--house 0] [--keep_items Fork,Lettuce,Kettle | all]
The first run downloads the AI2-THOR build (~800 MB, to ~/.ai2thor) and ProcTHOR-10k (~20 MB, to
~/.prior). A Unity window opens; drive the agent from THIS terminal: arrow keys move, Shift+arrows
turn and look, q quits. See the end of this file for picking up and inspecting from Python.
"""
import argparse
import platform
import time
import json
import os

import prior
from ai2thor.controller import Controller

THOR_COMMIT_ID = "b92f8068d993d8242fb920808a2814cdb5f7ed6e"  # objathor's pinned build: has CreateRuntimeAsset
SURFACES = ("CounterTop", "DiningTable", "SideTable", "CoffeeTable", "Desk")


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


def load_asset(asset_dir: str) -> dict:
    """<dir>/<id>.json from glb_to_thor.py, with its texture paths pointed at this machine's copy."""
    oid = os.path.basename(os.path.normpath(asset_dir))
    with open(os.path.join(asset_dir, f"{oid}.json")) as f:
        asset = json.load(f)
    for key in ("albedoTexturePath", "normalTexturePath"):
        asset[key] = os.path.abspath(os.path.join(asset_dir, os.path.basename(asset[key])))
    return asset


T0 = time.time()


def say(msg: str) -> None:
    """Timestamped progress, so a stall shows which step it happened in."""
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asset_dirs", nargs="*", help="folders holding <id>.json, albedo.png, normal.png")
    ap.add_argument("--house", type=int, default=0, help="ProcTHOR-10k train house to start searching from")
    ap.add_argument("--keep_items", default="Fork,Lettuce,Kettle",
                    help="comma-separated small-item types to keep (first of each); 'all' keeps the house as is")
    ap.add_argument("--smoke", action="store_true",
                    help="only open a built-in kitchen (no imports): checks Unity/Rosetta on its own")
    args = ap.parse_args()
    keep = None if args.keep_items == "all" else set(args.keep_items.split(","))

    say(f"python {platform.python_version()} on {platform.platform()} ({platform.machine()})")
    say("starting AI2-THOR; the first launch downloads ~800 MB and, on Apple Silicon, Rosetta "
        "translates the app, which can take several minutes (the window may say Not Responding meanwhile)")
    c = Controller(commit_id=THOR_COMMIT_ID, scene="FloorPlan1" if args.smoke else "Procedural",
                   width=960, height=720, fieldOfView=90, visibilityDistance=2.5, server_timeout=600)
    say("AI2-THOR is up")
    if args.smoke:
        ev = c.step(action="RotateRight")
        say(f"smoke test step ok: {ev.metadata['lastActionSuccess']}. Drive with the arrow keys; q quits.")
        c.interact()
        return c

    if not args.asset_dirs:
        raise SystemExit("give at least one asset folder, e.g. assets/pump_air (or use --smoke)")
    assets = [load_asset(d) for d in args.asset_dirs]
    for a in assets:
        say(f"importing {a['name']} ({len(a['vertices'])} vertices; Unity is busy while it parses this)")
        ev = c.step(action="CreateRuntimeAsset", asset=a)
        say(f"imported {a['name']}: {ev.metadata['lastActionSuccess']} {ev.metadata.get('errorMessage', '')}")

    say("loading ProcTHOR houses")
    houses = prior.load_dataset("procthor-10k")["train"]
    for hi in range(args.house, args.house + 50):  # first house with a counter or table
        house = declutter(houses[hi], keep)
        say(f"building house {hi}")
        c.step(action="CreateHouse", house=house)
        surf = [o for o in c.last_event.metadata["objects"] if o["objectType"] in SURFACES]
        if surf:
            break
    top = sorted(surf, key=lambda o: SURFACES.index(o["objectType"]))[0]
    bb = top["axisAlignedBoundingBox"]
    long_x = bb["size"]["x"] >= bb["size"]["z"]  # spread objects along the surface's long side
    span = (bb["size"]["x"] if long_x else bb["size"]["z"]) * 0.6
    objs = []
    for k, a in enumerate(assets):
        t = (k + 0.5) / len(assets) - 0.5
        pos = dict(x=bb["center"]["x"] + (t * span if long_x else 0),
                   y=bb["center"]["y"] + bb["size"]["y"] / 2 + a.get("halfExtents", {}).get("y", 0.1) + 0.02,
                   z=bb["center"]["z"] + (0 if long_x else t * span))
        objs.append({"assetId": a["name"], "id": f"{a['name']}_0", "kinematic": False, "position": pos,
                     "rotation": dict(x=0, y=0, z=0), "layer": "Procedural2", "material": None})
    house["objects"] = list(house["objects"]) + objs
    c.step(action="CreateHouse", house=house)
    for _ in range(30):
        c.step(action="AdvancePhysicsStep", timeStep=0.02)

    first = objs[0]["id"]
    poses = c.step(action="GetInteractablePoses", objectId=first, horizons=[0, 30],
                   standings=[True]).metadata["actionReturn"] or []
    for p in poses:  # stand where the first object is visible
        ev = c.step(action="TeleportFull", position=dict(x=p["x"], y=p["y"], z=p["z"]),
                    rotation=dict(x=0, y=p["rotation"], z=0), horizon=p["horizon"], standing=p["standing"])
        if any(o["objectId"] == first and o["visible"] for o in ev.metadata["objects"]):
            break
    say(f"house {hi}: placed {[o['id'] for o in objs]} on {top['objectId']}")
    say("Drive from THIS terminal (click it first): arrows move, Shift+arrows turn/look, q quits. "
        "The Unity window may show a spinning cursor while it waits for the next key; that is normal.")
    c.interact()
    return c


if __name__ == "__main__":
    controller = main()
    # After quitting interact(), the same controller is still live in `python -i view_local.py ...`:
    #   controller.step("PickupObject", objectId="pump_air_0", forceAction=True)   # must be visible and in reach
    #   controller.step("RotateHeldObject", rotation=dict(x=15, y=135, z=0))   # an Inspect pose
    #   controller.step("DropHandObject", forceAction=True)

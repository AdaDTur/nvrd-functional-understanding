"""
Scripted check (no model) that every action works on every pickupable object in an episode.

For each pickupable object: stand where AI2-THOR says it is visible, point at its on-screen centre,
pick_up(x, y) and check THAT object is now held, inspect (contact sheet saved), then put_down(x, y)
at the same point and check the hand is empty. Movement actions are each tried once at the start.

Usage (from nvrd/, AI2-THOR env vars as in embodied/README.md):
    venv_thor/bin/python embodied/thor/test_actions.py [asset_id ...]   # default: pump_air comb_hair
Output: embodied/thor/test_actions_out/ (one inspect sheet per object + report.json)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from env import ToolSelectionEnv  # noqa: E402
from inspect_in_thor import project_bbox  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.realpath(__file__)), "test_actions_out")


def main():
    assets = sys.argv[1:] or ["pump_air", "comb_hair"]
    os.makedirs(OUT, exist_ok=True)
    env = ToolSelectionEnv(gpu=0)
    env.reset({"task": "test", "candidates": assets, "target": assets[0], "house": 0, "seed": 1})
    c = env.c
    report = {"instances": env.instance, "movement": {}, "objects": []}

    for a in ("move_ahead", "move_back", "turn_left", "turn_right", "look_up", "look_down"):
        obs, _, _ = env.step({"action": a})
        report["movement"][a] = obs["message"]
    print("movement:", report["movement"], flush=True)

    targets = [o for o in c.last_event.metadata["objects"] if o["pickupable"]]
    print(f"{len(targets)} pickupable objects: {[o['objectId'] for o in targets]}", flush=True)
    for o in targets:
        oid, row = o["objectId"], {"object": o["objectId"]}
        poses = c.step(action="GetInteractablePoses", objectId=oid, horizons=[0, 30, 60],
                       standings=[True]).metadata["actionReturn"] or []
        # Try standing spots until a pick_up by pointing succeeds (AI2-THOR refuses some, e.g. when
        # lifting the object there would clip into something; a model agent would move too).
        point, tries = None, 0
        for p in poses[:80]:
            ev = c.step(action="TeleportFull", position=dict(x=p["x"], y=p["y"], z=p["z"]),
                        rotation=dict(x=0, y=p["rotation"], z=0), horizon=p["horizon"], standing=True)
            vis = next((x for x in ev.metadata["objects"] if x["objectId"] == oid), {}).get("visible")
            box = project_bbox(ev, oid)
            if not (vis and box):
                continue
            n = ev.frame.shape[0]
            x, y = (box[0] + box[2]) / 2 / n, (box[1] + box[3]) / 2 / n
            if not (0.05 < x < 0.95 and 0.05 < y < 0.95):
                continue
            tries += 1
            obs, _, _ = env.step({"action": "pick_up", "x": x, "y": y})
            if env.holding() == oid:
                point = (x, y)
                break
            if env.holding():  # pointed at oid but grabbed the object in front of it: put it back, move on
                env.step({"action": "put_down", "x": x, "y": min(y + 0.15, 0.95)})
                if env.holding():
                    c.step(action="DropHandObject", forceAction=True)
            if env.holding() is None and tries >= 8:
                break
        held = env.holding()
        row.update(pick_up=obs["message"] if tries else "no pose with the object visible", pickup_tries=tries,
                   held=held, picked_right_object=held == oid)
        if held:
            x, y = point
            obs, _, _ = env.step({"action": "inspect"})
            if obs["inspect_sheet"] is not None:
                path = os.path.join(OUT, f"inspect_{oid.split('|')[0]}_{len(report['objects'])}.png")
                obs["inspect_sheet"].save(path)
                row["inspect_sheet"] = path
            row["inspect"] = obs["message"]
            obs, _, _ = env.step({"action": "put_down", "x": x, "y": min(y + 0.15, 0.95)})  # just below it: the counter
            row.update(put_down=obs["message"], empty_after_put_down=env.holding() is None)
            if env.holding():  # leave the hand empty for the next object either way
                c.step(action="DropHandObject", forceAction=True)
        report["objects"].append(row)
        print(f"  {oid}: pick_up={row['pick_up']} (tries {row['pickup_tries']}) right_object={row['picked_right_object']} "
              f"inspect={'sheet' if row.get('inspect_sheet') else row.get('inspect')} "
              f"put_down={row.get('put_down')}", flush=True)

    obs, done, info = env.step({"action": "done"})
    report["done"] = info
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    ok = [r for r in report["objects"] if r.get("picked_right_object") and r.get("inspect_sheet") and r.get("empty_after_put_down")]
    print(f"\nall actions worked on {len(ok)}/{len(report['objects'])} objects -> {OUT}/report.json", flush=True)
    env.close()


if __name__ == "__main__":
    main()

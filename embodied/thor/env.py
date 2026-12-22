"""
Selection-only tool-use environment on AI2-THOR (ProcTHOR houses + our imported novel objects).

An episode places candidate objects (from embodied/assets/<id>/thor/) on a surface in a decluttered
ProcTHOR house, gives them neutral instance IDs (object_A, object_B, ... in a per-episode random
order, so an ID never hints at the function), and starts the agent at a random reachable pose. The
agent sees only its camera image, plus the Inspect contact sheet after an inspect action.

Actions (dicts, e.g. {"action": "pick_up", "x": 0.42, "y": 0.61}; x, y are fractions of the image
width/height from the top-left):
  move_ahead, move_back        0.25 m
  turn_left, turn_right        30 degrees
  look_up, look_down           30 degrees
  pick_up(x, y)                pick up whatever object is under that point (if close enough)
  put_down(x, y)               put the held object on whatever surface is under that point
  inspect                      turn the held object through the 10 canonical poses
                               (embodied/inspect_poses.json) and return the contact sheet
  done                         end the episode; success if the held object is the target
All object actions go through AI2-THOR's own interaction rules, so they work for any pickupable
object (our novel objects and the house's own items alike). AI2-THOR error messages are scrubbed of
object IDs before the agent sees them.
"""
import itertools
import json
import math
import os
import random
import re

from PIL import Image, ImageDraw, ImageFont

from inspect_in_thor import crop_around, declutter, project_bbox, TILE

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # embodied/
THOR_COMMIT_ID = "b92f8068d993d8242fb920808a2814cdb5f7ed6e"  # objathor's pinned build: has CreateRuntimeAsset
SURFACES = ("CounterTop", "DiningTable", "SideTable", "CoffeeTable", "Desk")
POSES = json.load(open(os.path.join(ROOT, "inspect_poses.json")))["poses"]

ACTIONS = {
    "move_ahead": ("MoveAhead", False), "move_back": ("MoveBack", False),
    "turn_left": ("RotateLeft", False), "turn_right": ("RotateRight", False),
    "look_up": ("LookUp", False), "look_down": ("LookDown", False),
    "pick_up": ("PickupObject", True), "put_down": ("PutObject", True),
    "inspect": (None, False), "done": (None, False),
}
ACTION_HELP = (
    "move_ahead / move_back: walk 0.25 m forward or back. turn_left / turn_right: turn 30 degrees. "
    "look_up / look_down: tilt the view 30 degrees. pick_up(x, y): pick up the object under point "
    "(x, y) of the current image (x, y from 0 to 1, origin top-left); it must be within reach. "
    "put_down(x, y): put what you hold on the surface under (x, y). inspect: turn the object you "
    "hold through 10 fixed views and get them back as one image. done: finish; your answer is the "
    "object you are holding."
)


class ToolSelectionEnv:
    def __init__(self, gpu: int = 0, size: int = 512, headless: bool = True):
        kw = {}
        if headless:
            from ai2thor.platform import CloudRendering
            kw.update(platform=CloudRendering, gpu_device=gpu)
        self.c = __import__("ai2thor.controller", fromlist=["Controller"]).Controller(
            commit_id=THOR_COMMIT_ID, scene="Procedural", width=size, height=size, fieldOfView=90,
            gridSize=0.25, rotateStepDegrees=30, snapToGrid=False,  # 30-degree turns need snapToGrid off
            visibilityDistance=1.5, server_timeout=300, **kw)
        self.loaded = set()
        self._houses = None

    # ----- episode setup -----
    def _houses_ds(self):
        if self._houses is None:
            import prior
            self._houses = prior.load_dataset("procthor-10k")["train"]
        return self._houses

    def _import(self, asset_id: str) -> dict:
        with open(os.path.join(ROOT, "assets", asset_id, "thor", f"{asset_id}.json")) as f:
            asset = json.load(f)
        if asset_id not in self.loaded:
            ev = self.c.step(action="CreateRuntimeAsset", asset=asset)
            if not ev.metadata["lastActionSuccess"]:
                raise RuntimeError(f"CreateRuntimeAsset {asset_id}: {ev.metadata['errorMessage']}")
            self.loaded.add(asset_id)
        return asset

    def _fresh_scene(self, asset_ids):
        """Reset AI2-THOR to an empty Procedural scene before each CreateHouse. CreateHouse on top of
        an existing house leaves the old objects' meshes behind as untracked duplicates (seen from an
        overhead camera: 2-5 lettuces where the metadata listed one), so every build starts clean.
        Imported runtime assets survive the reset (re-importing fails with "already exists"), so
        only assets not yet imported in this session are imported."""
        self.c.reset(scene="Procedural")
        for a in asset_ids:
            self._import(a)

    def reset(self, episode: dict) -> dict:
        """episode: {"task": str, "candidates": [asset ids], "target": asset id, "house": int,
        "keep_items": [types] or "all", "seed": int, "placement": {"inset_m", "min_gap_m"},
        "start": "near_surface" (default) or "anywhere"}"""
        rng = random.Random(episode.get("seed", 0))
        self.episode = episode
        keep = episode.get("keep_items", ["Fork", "Lettuce", "Kettle"])
        keep = None if keep == "all" else set(keep)
        assets = {a: self._import(a) for a in episode["candidates"]}

        order = list(episode["candidates"])
        rng.shuffle(order)
        self.instance = {a: f"object_{chr(65 + i)}" for i, a in enumerate(order)}  # asset -> neutral id
        self.target_id = self.instance[episode["target"]]

        houses = self._houses_ds()
        # 2026-12-22: five candidates often do not fit on the first surface; try the three largest surfaces of a house
        # (largest first), then the next house
        placed = None
        for hi in range(episode.get("house", 0), episode.get("house", 0) + 50):
            house = declutter(houses[hi], keep)
            self._fresh_scene(episode["candidates"])
            self.c.step(action="CreateHouse", house=house)
            surf = [o for o in self.c.last_event.metadata["objects"] if o["objectType"] in SURFACES]
            area = lambda o: o["axisAlignedBoundingBox"]["size"]["x"] * o["axisAlignedBoundingBox"]["size"]["z"]  # noqa: E731
            for top in sorted(surf, key=lambda o: -area(o))[:3]:
                try:
                    placed = (hi, top, self._layout(rng, house, top, order, assets, episode.get("placement", {})))
                    break
                except RuntimeError as e:
                    if os.environ.get("LAYOUT_DEBUG"):
                        print(f"      [layout] house {hi} {top['objectId']}: {e}", flush=True)
            if placed:
                break
        if not placed:
            raise RuntimeError("no house in 50 had a surface the candidates fit on")
        hi, top, house = placed
        self.house_index, self.surface_id = hi, top["objectId"]

        # Brighter, fixed lighting (ProcTHOR rooms render dim; agents called most views "too dark").
        self.c.step(action="RandomizeLighting", brightness=(1.6, 1.6), randomizeColor=False, synchronized=True)

        reach = self.c.step(action="GetReachablePositions").metadata["actionReturn"]
        bb = top["axisAlignedBoundingBox"]["center"]
        if episode.get("start", "near_surface") == "near_surface":
            # Selection study: start 0.8-1.8 m from the surface, turned toward it (+/- 20 degrees of
            # jitter), so the candidates are in view or nearly so. "anywhere" = random spawn (search).
            lo, hi_d = episode.get("start_dist", [0.8, 1.8])  # 2026-12-22: selection_v1 episodes start at 0.5-1.0 m
            near = [p for p in reach if lo <= math.hypot(p["x"] - bb["x"], p["z"] - bb["z"]) <= hi_d] or reach
            start = rng.choice(near)
            yaw = math.degrees(math.atan2(bb["x"] - start["x"], bb["z"] - start["z"])) + rng.uniform(-20, 20)
        else:
            start, yaw = rng.choice(reach), rng.choice(range(0, 360, 30))
        self.c.step(action="TeleportFull", position=start, rotation=dict(x=0, y=yaw % 360, z=0),
                    horizon=30, standing=True)
        self.steps, self.n_inspect, self.trajectory = 0, 0, []
        self.inspected = set()  # 2026-12-22 (v2 forced-inspect condition): instance ids inspected so far
        return self.observe("Episode started.")

    def scene_view(self, max_dist=1.6, letters=True):
        """2026-12-22, static condition ("pick from the scene view"): after reset(), find the standing spot and camera
        angle from which all candidates are in frame and the smallest one looks largest, and return
        (labelled scene image, [labelled close-up crop per candidate], {letter: instance id}). Letters A-E follow the
        episode's neutral instance ids (object_A ...), which are already in a random order."""
        from inspect_in_thor import project_bbox, crop_around
        import numpy as np
        md = self.c.last_event.metadata
        surf = next(o for o in md["objects"] if o["objectId"] == self.surface_id)
        cx, cz = surf["axisAlignedBoundingBox"]["center"]["x"], surf["axisAlignedBoundingBox"]["center"]["z"]
        ids = sorted(self.instance.values())
        reach = self.c.step(action="GetReachablePositions").metadata["actionReturn"]
        spots = sorted((p for p in reach if math.hypot(p["x"] - cx, p["z"] - cz) <= max_dist),
                       key=lambda p: math.hypot(p["x"] - cx, p["z"] - cz))[:40]
        W = self.c.last_event.frame.shape[1]
        best = None
        for p in spots:
            yaw = math.degrees(math.atan2(cx - p["x"], cz - p["z"])) % 360
            for horizon in (30, 45, 60):
                ev = self.c.step(action="TeleportFull", position=p, rotation=dict(x=0, y=yaw, z=0), horizon=horizon,
                                 standing=True)
                if not ev.metadata["lastActionSuccess"]:
                    continue
                boxes = {i: project_bbox(ev, i) for i in ids}
                if any(b is None or b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > W for b in boxes.values()):
                    continue
                score = min(max(b[2] - b[0], b[3] - b[1]) for b in boxes.values())
                if best is None or score > best[0]:
                    best = (score, p, yaw, horizon)
        if best is None:
            raise RuntimeError("no viewpoint shows all candidates")
        _, p, yaw, horizon = best
        COLS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (0, 128, 128)]
        letter = {i: i.split("_")[-1] for i in ids}  # object_A -> A
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
        except OSError:
            font = ImageFont.load_default()
        # close-ups (2026-12-22: crops of the overview were tiny and caught neighbours): for each object, stand at the
        # nearest reachable spot, look at it, and crop tightly around its box
        crops = []
        for k, i in enumerate(ids):
            o = next(o for o in self.c.last_event.metadata["objects"] if o["objectId"] == i)
            ox, oz = o["position"]["x"], o["position"]["z"]
            near = sorted(reach, key=lambda q: math.hypot(q["x"] - ox, q["z"] - oz))[:12]
            shot = None
            for q in near:
                yw = math.degrees(math.atan2(ox - q["x"], oz - q["z"])) % 360
                for hz in (45, 60, 30):
                    ev = self.c.step(action="TeleportFull", position=q, rotation=dict(x=0, y=yw, z=0), horizon=hz,
                                     standing=True)
                    b = project_bbox(ev, i) if ev.metadata["lastActionSuccess"] else None
                    if b and b[0] >= 0 and b[1] >= 0 and b[2] <= W and b[3] <= W:
                        shot = (ev.frame, b)
                        break
                if shot:
                    break
            if shot is None:
                crops.append(Image.new("RGB", (256, 256), "white"))
                continue
            fr, b = shot
            c = crop_around(fr, b, pad=1.4).copy()
            d = ImageDraw.Draw(c)
            d.rectangle([0, 0, c.width - 1, c.height - 1], outline=COLS[k], width=6)
            d.rectangle([6, 6, 34, 34], fill=COLS[k])
            d.text((13, 8), letter[i], fill=(255, 255, 255), font=font)
            crops.append(c)
        # the overview: every object outlined in its colour, its letter in a tag at the box's top-left corner
        ev = self.c.step(action="TeleportFull", position=p, rotation=dict(x=0, y=yaw, z=0), horizon=horizon, standing=True)
        frame = ev.frame
        boxes = {i: project_bbox(ev, i) for i in ids}
        scene = Image.fromarray(frame).copy()
        dr = ImageDraw.Draw(scene)
        for k, i in enumerate(ids):
            x0, y0, x1, y1 = boxes[i]
            if letters:
                dr.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=COLS[k], width=3)
                tx, ty = max(x0 - 2, 0), max(y0 - 26, 0)
                dr.rectangle([tx, ty, tx + 24, ty + 24], fill=COLS[k])
                dr.text((tx + 6, ty + 1), letter[i], fill=(255, 255, 255), font=font)
        self.scene_pose = {"position": p, "yaw": yaw, "horizon": horizon}
        return scene, crops, {letter[i]: i for i in ids}

    def _layout(self, rng, house, top, order, assets, placement):
        """Shuffle everything on the chosen surface: the candidates AND the house's own items on it
        (e.g. the kept fork, lettuce, kettle) get random positions inside the surface's top inset by
        placement["inset_m"] (default 0.10 m), at least placement["min_gap_m"] (default 0.08 m)
        apart (footprints as circles), with random yaw.

        The house is built once with the candidates added, then every object is moved with
        TeleportObject: rebuilding the house with new positions does not work, because CreateHouse
        mostly keeps objects that already exist where they were. After physics settles, an object
        off the surface (e.g. an L-shaped counter's bounding box also covers empty floor) or a pair
        closer than half the gap triggers a redraw."""
        inset = placement.get("inset_m", 0.10)
        gap = placement.get("min_gap_m", 0.08)
        bb = top["axisAlignedBoundingBox"]
        cx, cz, top_y = bb["center"]["x"], bb["center"]["z"], bb["center"]["y"] + bb["size"]["y"] / 2
        x0, x1 = cx - bb["size"]["x"] / 2 + inset, cx + bb["size"]["x"] / 2 - inset
        z0, z1 = cz - bb["size"]["z"] / 2 + inset, cz + bb["size"]["z"] / 2 - inset

        h = dict(house)
        h["objects"] = list(house["objects"]) + [
            {"assetId": a, "id": self.instance[a], "kinematic": False,
             "position": dict(x=cx, y=top_y + 0.5 + 0.3 * k, z=cz), "rotation": dict(x=0, y=0, z=0),
             "layer": "Procedural2", "material": None} for k, a in enumerate(order)]
        self._fresh_scene(order)
        ev = self.c.step(action="CreateHouse", house=h)
        if not ev.metadata["lastActionSuccess"]:
            raise RuntimeError(f"CreateHouse with candidates: {ev.metadata['errorMessage']}")
        md = {o["objectId"]: o for o in ev.metadata["objects"]}
        kept = next(o for o in house["objects"] if o["id"] == top["objectId"]).get("children", [])

        items = []  # (objectId, footprint radius, half height)
        for ch in kept:
            sz = md.get(ch["id"], {}).get("axisAlignedBoundingBox", {}).get("size", {"x": 0.2, "y": 0.2, "z": 0.2})
            items.append((ch["id"], max(sz["x"], sz["z"]) / 2, sz["y"] / 2))
        for a in order:
            he = assets[a].get("halfExtents", {"x": 0.1, "y": 0.1, "z": 0.1})
            items.append((self.instance[a], max(he["x"], he["z"]), he["y"]))

        bad = ["(no spots found)"]
        for _attempt in range(20):
            spots = []
            for _, r, _ in items:
                for _ in range(500):
                    x, z = rng.uniform(x0 + r, x1 - r), rng.uniform(z0 + r, z1 - r)
                    if all(math.hypot(x - px, z - pz) >= r + pr + gap for px, pz, pr in spots):
                        spots.append((x, z, r))
                        break
                else:
                    break
            if len(spots) < len(items):
                continue  # did not fit; redraw
            for (oid, _, half_h), (x, z, _) in zip(items, spots):
                self.c.step(action="TeleportObject", objectId=oid, forceAction=True,
                            position=dict(x=x, y=top_y + half_h + 0.02, z=z),
                            rotation=dict(x=0, y=rng.uniform(0, 360), z=0))
            for _ in range(30):
                self.c.step(action="AdvancePhysicsStep", timeStep=0.02)
            # Judge the settled result, not the requested spots: objects roll and tip a few cm as
            # physics settles (lettuce, the comb), which is fine as long as everything is still on
            # the surface and every pair keeps at least half the requested gap edge to edge.
            now = {o["objectId"]: o for o in self.c.last_event.metadata["objects"]}
            bad = [oid for oid, _, _ in items
                   if oid not in now or now[oid]["position"]["y"] < top_y - 0.05
                   or not (x0 - inset <= now[oid]["position"]["x"] <= x1 + inset
                           and z0 - inset <= now[oid]["position"]["z"] <= z1 + inset)]
            if not bad:
                for (ia, ra, _), (ib, rb, _) in itertools.combinations(items, 2):
                    pa, pb = now[ia]["position"], now[ib]["position"]
                    if math.hypot(pa["x"] - pb["x"], pa["z"] - pb["z"]) < ra + rb + gap / 2:
                        bad += [ia, ib]
            if os.environ.get("LAYOUT_DEBUG"):
                print(f"      [layout] attempt {_attempt + 1}: {'ok' if not bad else 'redraw, ' + str(sorted(set(bad)))}", flush=True)
            if not bad:
                self.layout = {oid: dict(x=round(now[oid]["position"]["x"], 3), z=round(now[oid]["position"]["z"], 3))
                               for oid, _, _ in items}
                return h
        raise RuntimeError(f"could not lay out {len(items)} objects on {top['objectId']} in 20 tries (last off: {bad})")

    # ----- observations -----
    def holding(self):
        inv = self.c.last_event.metadata.get("inventoryObjects") or []
        return inv[0]["objectId"] if inv else None

    def observe(self, message: str, sheet=None) -> dict:
        return {"frame": Image.fromarray(self.c.last_event.frame), "holding": self.holding() is not None,
                "message": message, "inspect_sheet": sheet}

    def _scrub(self, msg: str) -> str:
        """Replace any object ID (ours or the house's) in an AI2-THOR message with 'the object'."""
        ids = [o["objectId"] for o in self.c.last_event.metadata["objects"]]
        for i in sorted(ids, key=len, reverse=True):
            msg = msg.replace(i, "the object")
        msg = re.sub(r"\btrace:.*", "", msg, flags=re.S)  # Unity stack traces
        return msg.strip()[:300]

    # ----- actions -----
    def step(self, action: dict):
        name = action.get("action")
        self.steps += 1
        done, info = False, {}
        if name not in ACTIONS:
            obs = self.observe(f"Unknown action {name!r}. Valid actions: {', '.join(ACTIONS)}.")
        elif name == "done" and self.episode.get("inspect") and self.episode.get("mode") != "static" and \
                len(self.inspected) < len(self.instance):
            # v2 forced-inspect condition: no answer until every object on the surface has been inspected
            obs = self.observe(f"Not yet: you must pick up and inspect every object on the surface before answering "
                               f"({len(self.inspected)} of {len(self.instance)} inspected so far).")
        elif name == "done":
            held = self.holding()
            done = True
            info = {"held": held, "target": self.target_id, "success": held == self.target_id}
            obs = self.observe("Episode finished.")
        elif name == "inspect":
            obs = self.inspect()
        else:
            thor_action, pointed = ACTIONS[name]
            kw = {}
            if pointed:
                try:
                    x, y = float(action["x"]), float(action["y"])
                except (KeyError, TypeError, ValueError):
                    obs = self.observe(f"{name} needs numeric x and y between 0 and 1.")
                    return self._log(action, obs, done, info)
                kw = dict(x=min(max(x, 0.0), 1.0), y=min(max(y, 0.0), 1.0))
                if name == "pick_up" and self.holding():
                    obs = self.observe("You are already holding an object; put it down first.")
                    return self._log(action, obs, done, info)
                if name == "put_down" and not self.holding():
                    obs = self.observe("You are not holding anything.")
                    return self._log(action, obs, done, info)
            if name == "put_down":
                ev = self._put_down(kw["x"], kw["y"])
            else:
                ev = self.c.step(action=thor_action, **kw)
            ok = ev.metadata["lastActionSuccess"]
            obs = self.observe("OK." if ok else f"That did not work: {self._scrub(ev.metadata['errorMessage']) or 'no reason given'}.")
        return self._log(action, obs, done, info)

    def _put_down(self, x: float, y: float):
        """put_down(x, y) -> the visible receptacle whose on-screen box contains the point, nearest
        first. AI2-THOR's own PutObject(x, y) raycasts from the camera, and the held object floats
        in front of the camera, so the ray often hit the held object itself ("target object is NOT
        a receptacle") instead of the counter behind it."""
        md = self.c.last_event.metadata
        n = self.c.last_event.frame.shape[0]
        px, py = x * n, y * n
        held = self.holding()
        hits = []
        for o in md["objects"]:
            # Not o["visible"]: THOR computes it from the object's centre, so a long counter whose
            # centre is far away reads as invisible even when the pointed-at part is right there.
            if not o.get("receptacle") or o["objectId"] == held or o.get("distance", 99) > 2.5:
                continue
            box = project_bbox(self.c.last_event, o["objectId"])
            if box and box[0] <= px <= box[2] and box[1] <= py <= box[3]:
                hits.append((o.get("distance", 99), o["objectId"]))
        for _, rid in sorted(hits):
            ev = self.c.step(action="PutObject", objectId=rid)
            if ev.metadata["lastActionSuccess"]:
                return ev
            # AI2-THOR only searches the part of the surface in view for room; a large object (the
            # kettle) can fail there. put_down means "on that surface", so allow any free spot on it.
            ev = self.c.step(action="PutObject", objectId=rid, forceAction=True)
            if ev.metadata["lastActionSuccess"]:
                return ev
        return self.c.step(action="PutObject", x=x, y=y)  # nothing matched: let AI2-THOR report why

    def inspect(self) -> dict:
        held = self.holding()
        if not held:
            return self.observe("You are not holding anything to inspect.")
        self.n_inspect += 1
        self.inspected.add(held)
        cols, label_h = 5, 30
        rows = math.ceil(len(POSES) / cols)
        sheet = Image.new("RGB", (cols * TILE, rows * (TILE + label_h)), "white")
        draw = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        except OSError:
            font = ImageFont.load_default()
        for i, pose in enumerate(POSES):
            # Same view as inspect_views.py for our assets: THOR yaw = 180 - yaw (left-handed axes).
            ev = self.c.step(action="RotateHeldObject", rotation=dict(x=pose["pitch"], y=180 - pose["yaw"], z=0))
            box = project_bbox(ev, held)
            tile = crop_around(ev.frame, box) if box else Image.fromarray(ev.frame).resize((TILE, TILE))
            x, y = (i % cols) * TILE, (i // cols) * (TILE + label_h)
            sheet.paste(tile, (x, y + label_h))
            draw.text((x + 10, y + 5), f"{i + 1}. {pose['name']}", fill=(40, 48, 58), font=font)
        self.c.step(action="RotateHeldObject", rotation=dict(x=0, y=180, z=0))  # back to facing the agent
        return self.observe("Here are 10 views of the object you are holding.", sheet=sheet)

    def inspect_all(self):
        """2026-12-22, static forced-inspect condition: the 10-view inspection sheet of every candidate, exactly as the
        embodied inspect action renders it (held in front of the camera). Call AFTER scene_view(): objects are picked up
        from the nearest reachable spot and dropped afterwards, so the layout is not kept. Returns {instance id: sheet}."""
        sheets = {}
        reach = self.c.step(action="GetReachablePositions").metadata["actionReturn"]
        for i in sorted(self.instance.values()):
            o = next(o for o in self.c.last_event.metadata["objects"] if o["objectId"] == i)
            ox, oz = o["position"]["x"], o["position"]["z"]
            ok = False
            for q in sorted(reach, key=lambda q: math.hypot(q["x"] - ox, q["z"] - oz))[:8]:
                yw = math.degrees(math.atan2(ox - q["x"], oz - q["z"])) % 360
                self.c.step(action="TeleportFull", position=q, rotation=dict(x=0, y=yw, z=0), horizon=45, standing=True)
                if self.c.step(action="PickupObject", objectId=i, forceAction=True).metadata["lastActionSuccess"]:
                    ok = True
                    break
            if not ok:
                raise RuntimeError(f"could not pick up {i} to inspect it")
            sheets[i] = self.inspect()["inspect_sheet"]
            self.c.step(action="DropHandObject", forceAction=True)
            if self.holding():
                self.c.step(action="DisableObject", objectId=i)
        return sheets

    def _log(self, action, obs, done, info):
        self.trajectory.append({"step": self.steps, "action": action, "message": obs["message"],
                                "holding": obs["holding"], **({"result": info} if info else {})})
        return obs, done, info

    def close(self):
        self.c.stop()

"""
RoboCasa pilot (2026-12-31, user: "Pilot it now"): one selection layout rendered in a RoboCasa kitchen, with the
same images the AI2-THOR runner gives the models (static_select.py): the scene with lettered objects, a close-up per
object, the 10-view inspect sheet and the parts sheet.

Objects come from mjcf_export.py (embodied/assets/<name>/mjcf/). Poses are SET (no held-object rotation through an
action API, the AI2-THOR bug of 2026-12-30); views are rendered with MuJoCo's renderer from free cameras.

Usage (from nvrd/): MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=<gpu> venv_robocasa/bin/python embodied/robocasa/pilot.py \
    <layout_id> [--episodes embodied/episodes/selection_v4.json] [--layout 1 --style 1] [--out DIR]
"""
import argparse
import json
import math
import os
import re

import mujoco
import numpy as np
import robosuite
from PIL import Image, ImageDraw, ImageFont
from robocasa.environments.kitchen.kitchen import Kitchen
from robocasa.models.fixtures import FixtureType

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)  # embodied/
POSES = json.load(open(os.path.join(ROOT, "inspect_poses.json")))["poses"]
PART_OVERVIEW_POSES = [0, 2, 4, 6, 8]  # as AI2-THOR: turn 0, 90, 180, 270 and top
TILE = 384
OURS = os.path.join(ROOT, "assets")


class ToolSelection(Kitchen):
    """a kitchen with our objects on one counter (their order = the layout's candidates)"""

    def __init__(self, tool_paths=(), *args, **kwargs):
        self.tool_paths = list(tool_paths)
        super().__init__(*args, **kwargs)

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        self.counter = self.register_fixture_ref("counter", dict(id=FixtureType.COUNTER, size=(0.9, 0.5)))
        self.init_robot_base_ref = self.counter

    def _get_obj_cfgs(self):
        return [dict(name=f"tool_{i}", obj_groups=p, placement=dict(
            fixture=self.counter, size=(0.9, 0.45), pos=(0, -0.6), rotation=(-math.pi, math.pi),
            # render() lines the objects up itself: no overlap checks here (they made RoboCasa rebuild the kitchen
            # up to ~20 times for 5 objects)
            ensure_valid_placement=False, ensure_object_boundary_in_range=False))
            for i, p in enumerate(self.tool_paths)]

    def sample_object(self, groups, **kwargs):  # our objects are not in RoboCasa's registry
        if isinstance(groups, str) and groups.startswith(OURS):
            return dict(mjcf_path=groups, scale=1.0), dict(mjcf_path=groups, cat="tool", groups=[],
                                                           groups_containing_sampled_obj=[], split=None)
        return super().sample_object(groups, **kwargs)


def font(size):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


class Shooter:
    def __init__(self, env, size=512):
        self.env = env
        self.m, self.d = env.sim.model._model, env.sim.data._data
        self.m.vis.global_.offwidth = max(self.m.vis.global_.offwidth, size)
        self.m.vis.global_.offheight = max(self.m.vis.global_.offheight, size)
        self.r = mujoco.Renderer(self.m, size, size)
        self.size = size
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[1] = 1  # visual geoms only (no collision hulls)
        self.robot_geoms = [g for g in range(self.m.ngeom)
                            if mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[g])
                            and mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[g]).startswith(
                                ("robot", "mobilebase", "gripper", "left_eef", "right_eef"))]

    def hide_robot(self):
        for g in self.robot_geoms:
            self.m.geom_rgba[g, 3] = 0
            self.m.geom_matid[g] = -1

    def hide_above(self, z_top, keep=("wall", "floor")):
        """hide what hangs over the counter (upper cabinets, hood, microwave): close and top views get no ceiling"""
        mujoco.mj_forward(self.m, self.d)
        for g in range(self.m.ngeom):
            n = (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or "") + \
                (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[g]) or "")
            if self.d.geom_xpos[g][2] > z_top and not any(k in n.lower() for k in keep):
                self.m.geom_rgba[g, 3] = 0
                self.m.geom_matid[g] = -1

    def cam(self, lookat, dist, az, el):
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:], c.distance, c.azimuth, c.elevation = lookat, dist, az, el
        return c

    def shot(self, cam):
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, camera=cam, scene_option=self.opt)
        return Image.fromarray(self.r.render())

    def project(self, cam, p):
        """pixel of world point p for a free camera (MuJoCo: azimuth about z, elevation negative = from above)"""
        az, el = math.radians(cam.azimuth), math.radians(cam.elevation)
        fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        pos = np.array(cam.lookat) - cam.distance * fwd
        right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        v = np.asarray(p) - pos
        z = v @ fwd
        f = 0.5 * self.size / math.tan(math.radians(self.m.vis.global_.fovy) / 2)
        return self.size / 2 + f * (v @ right) / z, self.size / 2 - f * (v @ up) / z


def obj_info(env, i):
    o = env.objects[f"tool_{i}"]
    m = env.sim.model._model
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, o.root_body)
    jid = m.body_jntadr[bid]
    bodies = {b for b in range(m.nbody) if b == bid or m.body_parentid[b] == bid}
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies]
    named = [(g, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "") for g in geoms]
    vis = sorted((int(re.search(r"part_(\d+)$", n).group(1)), g) for g, n in named if re.search(r"part_(\d+)$", n))
    return bid, m.jnt_qposadr[jid], [g for _, g in vis]


def quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def axis_quat(axis, deg):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), math.radians(deg))
    return q


def render(ep, out, seed, layout_ids=-1, style_ids=-1, parts_too=True):
    """render one layout of the episodes into out/ in static_select.Layout's format"""
    names = ep["candidates"]
    os.makedirs(out, exist_ok=True)
    env = robosuite.make("ToolSelection", tool_paths=[os.path.join(OURS, n, "mjcf", "model.xml") for n in names],
                         robots="PandaOmron", has_renderer=False, has_offscreen_renderer=False,
                         use_camera_obs=False, ignore_done=True, layout_ids=layout_ids, style_ids=style_ids,
                         seed=seed, translucent_robot=False)
    env.reset()
    sh = Shooter(env)
    sh.hide_robot()
    m, d = sh.m, sh.d

    infos = [obj_info(env, i) for i in range(len(names))]
    # the counter's front faces -y in its own frame: u runs along the counter, n points out of its front
    rot = float(getattr(env.counter, "rot", 0.0))
    u, n = np.array([math.cos(rot), math.sin(rot), 0]), np.array([math.sin(rot), -math.cos(rot), 0])
    az = math.degrees(math.atan2(-n[1], -n[0]))  # cameras look into the counter
    # one row along the counter, 12 cm in from its front edge, 6 cm gaps (as AI2-THOR's placement), centred on the
    # sampler's mean position; RoboCasa's sampler only put each object on the counter
    rng = np.random.default_rng(seed)
    sampled = np.array([d.xpos[bid].copy() for bid, _, _ in infos])
    widths = [2 * max(m.geom_rbound[g] for g in vis) * 0.8 for _, _, vis in infos]
    front = float(np.max(sampled @ n))  # nearest sampled object to the front edge
    centre = sampled.mean(0)
    total = sum(widths) + 0.06 * (len(widths) - 1)
    order = rng.permutation(len(infos))
    tool_bodies = {bid for bid, _, _ in infos}

    # one row, or two (front and 22 cm behind) when one would be longer than 0.9 m
    rows_ = [list(order)] if total <= 0.9 else [list(order[: (len(order) + 1) // 2]), list(order[(len(order) + 1) // 2:])]

    def row(shift):
        out = {}
        for r, ids in enumerate(rows_):
            tot = sum(widths[i] for i in ids) + 0.06 * (len(ids) - 1)
            x = -tot / 2
            for i in ids:
                out[i] = centre + u * (shift + x + widths[i] / 2) + n * (front - centre @ n - 0.10 - 0.22 * r)
                x += widths[i] + 0.06
        return out

    def supported(pos):
        """every object's footprint (5 points) is on counter top (no sink, no edge) just under it"""
        for i, p in pos.items():
            for du in (-0.45, 0, 0.45):
                for dn in ((-0.05, 0.05) if du else (0,)):
                    pt = p + u * du * widths[i] + n * dn + [0, 0, 0.3]
                    gid = np.array([-1], np.int32)
                    dist = mujoco.mj_ray(m, d, pt, np.array([0, 0, -1.0]), None, 1, -1, gid)
                    if gid[0] < 0 or m.geom_bodyid[gid[0]] in tool_bodies:
                        continue  # the ray hit one of our objects (still at the sampled spots): not decisive
                    name = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid[0]]) or "").lower()
                    if "sink" in name or not "counter" in name or abs((0.3 - dist) - (p[2] - pt[2] + 0.3)) > 0.04:
                        return False
        return True

    for i, (_, qa, _) in enumerate(infos):  # out of the way while probing
        d.qpos[qa + 2] += 5
    mujoco.mj_forward(m, d)
    for shift in sorted(np.arange(-2.0, 2.01, 0.05), key=abs):
        pos = row(shift)
        if supported(pos):
            break
    else:
        raise RuntimeError("no free stretch of counter for the row")
    for i, (_, qa, _) in enumerate(infos):
        d.qpos[qa + 2] -= 5
        d.qpos[qa:qa + 2] = pos[i][:2]
    mujoco.mj_forward(m, d)
    centres = [d.xpos[bid].copy() for bid, _, _ in infos]
    mid = np.mean(centres, axis=0)
    sh.hide_above(min(c[2] for c in centres) + 0.25)
    letters = {chr(65 + k): i for k, i in enumerate(rng.permutation(len(names)))}
    names_parts = {i: json.load(open(os.path.join(OURS, names[i], "mjcf", "parts.json")))["parts"] for i in range(len(names))}

    # scene with letters
    spread = max(np.linalg.norm(c[:2] - mid[:2]) for c in centres)
    cam = sh.cam(mid, 0.8 + 1.2 * spread, az, -40)
    img = sh.shot(cam)
    dr, f = ImageDraw.Draw(img), font(30)
    for L, i in letters.items():
        x, y = sh.project(cam, centres[i] + [0, 0, 0.04])
        dr.ellipse((x - 20, y - 20, x + 20, y + 20), fill=(255, 255, 255), outline=(20, 20, 20), width=2)
        dr.text((x - 10, y - 17), L, fill=(20, 20, 20), font=f)
    img.save(os.path.join(out, "scene.png"), compress_level=1)

    # close-ups
    for L, i in letters.items():
        sh.shot(sh.cam(centres[i], 0.45, az, -50)).save(os.path.join(out, f"crop_{L}.png"), compress_level=1)

    # 10-view inspect sheets: the object lifted 15 cm above its spot, turned in place; camera fixed
    def views(i, pose_ids, show=None, colour=False):
        bid, qa, vis = infos[i]
        q0 = d.qpos[qa:qa + 7].copy()
        mat_ids = [m.geom_matid[g] for g in vis]
        saved = (m.mat_rgba.copy(), m.mat_texid.copy(), m.mat_emission.copy(), m.mat_specular.copy(), m.mat_shininess.copy())
        gsaved = (m.geom_matid.copy(), m.geom_rgba.copy())
        for k, (g, mid_) in enumerate(zip(vis, mat_ids)):
            if show is not None and k != show:
                m.mat_rgba[mid_, 3] = 0
            if colour:
                part = names_parts[i][k]
                m.geom_matid[g] = -1  # plain colour, no texture (geom rgba is used without a material)
                m.geom_rgba[g] = [c / 255 for c in part["colour"]] + [1]
        tiles = []
        for pid in pose_ids:
            p = POSES[pid]
            rot = quat_mul(axis_quat([0, 0, 1], az + 180 + p["yaw"]), axis_quat([0, 1, 0], 0))
            if p["pitch"] == -90:  # bottom: flip the object over
                rot = quat_mul(axis_quat([0, 0, 1], az + 180), axis_quat([1, 0, 0], 180))
            d.qpos[qa:qa + 3] = centres[i] + [0, 0, 0.15]
            d.qpos[qa + 3:qa + 7] = rot
            el = -89 if p["pitch"] in (90, -90) else -15
            mujoco.mj_forward(m, d)
            shown = vis if show is None else [vis[show]]  # frame what is shown: the object, or the one part
            pts = np.array([d.geom_xpos[g] for g in shown])
            look = pts.mean(0)
            reach = max(np.linalg.norm(d.geom_xpos[g] - look) + m.geom_rbound[g] * 0.85 for g in shown)
            tiles.append(sh.shot(sh.cam(look, max(0.12, 2.6 * reach), az, el)))
        d.qpos[qa:qa + 7] = q0
        m.mat_rgba[:], m.mat_texid[:], m.mat_emission[:], m.mat_specular[:], m.mat_shininess[:] = saved
        m.geom_matid[:], m.geom_rgba[:] = gsaved
        return tiles

    def ten(tiles, title, path):
        cols, lh = 5, 30
        s = Image.new("RGB", (cols * TILE, 2 * (TILE + lh) + 40), "white")
        dr = ImageDraw.Draw(s)
        dr.text((10, 5), title, fill=(0, 0, 0), font=font(28))
        for k, (p, t) in enumerate(zip(POSES, tiles)):
            x, y = (k % cols) * TILE, 40 + (k // cols) * (TILE + lh)
            s.paste(t.resize((TILE, TILE)), (x, y + lh))
            dr.text((x + 10, y + 5), f"{k + 1}. {p['name']}", fill=(40, 48, 58), font=font(20))
        s.save(path, compress_level=1)

    nparts = {}
    for L, i in letters.items():
        ten(views(i, range(len(POSES))), f"Object {L}: 10 views", os.path.join(out, f"inspect_{L}.png"))
        if not parts_too:
            continue
        for k in range(len(names_parts[i])):
            ten(views(i, range(len(POSES)), show=k), f"Object {L}, part {k + 1}: 10 views",
                os.path.join(out, f"part_{L}_{k + 1}.png"))
        nparts[L] = len(names_parts[i])

        if not parts_too:
            continue
        parts = names_parts[i]
        expl = [os.path.join(OURS, names[i], "thor_parts", f"exploded_{k}.png") for k in range(5)]
        rows = [("All parts", None, views(i, PART_OVERVIEW_POSES, colour=True))]
        if all(map(os.path.isfile, expl)):
            rows.append(("Exploded", None, [Image.open(x).convert("RGB") for x in expl]))
        rows += [(f"Part {k + 1}", tuple(p["colour"]), views(i, PART_OVERVIEW_POSES, show=k)) for k, p in enumerate(parts)]
        t, lw = TILE // 2, 200
        s = Image.new("RGB", (lw + 5 * t, 40 + len(rows) * t), "white")
        dr = ImageDraw.Draw(s)
        dr.text((10, 5), f"Object {L}: its parts", fill=(0, 0, 0), font=font(28))
        for r, (label, col, tiles) in enumerate(rows):
            y = 40 + r * t
            if col:
                dr.rectangle((10, y + t // 2 - 14, 38, y + t // 2 + 14), fill=col)
            dr.text((48 if col else 10, y + t // 2 - 14), label, fill=(40, 48, 58), font=font(24))
            for c, tile in enumerate(tiles):
                s.paste(tile.resize((t, t)), (lw + c * t, y))
        s.save(os.path.join(out, f"parts_{L}.png"), compress_level=1)
    ids = {i: f"object_{L}" for L, i in letters.items()}
    json.dump({"letters": {L: f"object_{L}" for L in letters}, "instance": {names[i]: ids[i] for i in ids},
               "target_id": ids[names.index(ep["target"])], "view": {"kitchen": [int(env.layout_id), int(env.style_id)]},
               "sheets": True, **({"parts": nparts} if parts_too else {})}, open(os.path.join(out, "meta.json"), "w"))
    env.close()
    sh.r.close()


def gpu_taken_by_others():
    """True if a process of another user is on this worker's GPU (MUJOCO_EGL_DEVICE_ID = nvidia-smi index)."""
    import subprocess, getpass
    dev = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    if dev is None:
        return False
    try:
        q = lambda a: subprocess.run(["nvidia-smi", a, "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
        uuid = dict(l.split(", ") for l in q("--query-gpu=index,uuid").strip().splitlines()).get(dev)
        me = getpass.getuser()
        for l in q("--query-compute-apps=pid,gpu_uuid").strip().splitlines():
            pid, g = [x.strip() for x in l.split(",")]
            if g == uuid:
                u = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
                if u and u != me:
                    return True
    except Exception:  # noqa: BLE001
        return False
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout_id", nargs="?", help="one layout (pilot); omit with --all")
    ap.add_argument("--episodes", default=os.path.join(ROOT, "episodes", "selection_v4.json"))
    ap.add_argument("--layout", type=int, default=-1, help="RoboCasa kitchen layout (-1: varied per layout)")
    ap.add_argument("--style", type=int, default=-1, help="RoboCasa kitchen style (-1: varied per layout)")
    ap.add_argument("--all", action="store_true", help="every layout, shared claim queue (several workers / machines)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    eps = [e for e in json.load(open(args.episodes)) if "missing" not in e]
    stem = os.path.splitext(os.path.basename(args.episodes))[0]
    base = args.out or os.path.join(ROOT, "runs", "_renders_robocasa", stem)
    by_layout = {}
    for e in eps:
        by_layout.setdefault(e.get("layout_id", e["id"]), []).append(e)
    keys = list(by_layout) if args.all else [args.layout_id]
    for key in keys:
        rdir = os.path.join(base, key)
        if args.all and gpu_taken_by_others():
            print("another user is on this GPU: stopping", flush=True)
            return
        if args.all:
            if os.path.isfile(os.path.join(rdir, "meta.json")):
                continue
            os.makedirs(rdir, exist_ok=True)
            try:
                os.close(os.open(os.path.join(rdir, ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        parts_too = any(e.get("inspect_part", "none") != "none" for e in by_layout[key])
        seed0 = int.from_bytes(key.encode()[-8:], "little") % (2 ** 31)  # the same kitchen every time for a layout
        for attempt in range(6):  # a kitchen without a free stretch of counter: try another one
            try:
                render(by_layout[key][0], rdir, seed0 + attempt, args.layout, args.style, parts_too)
                print(f"{key}: rendered", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                print(f"{key}: attempt {attempt + 1} failed: {e!r}", flush=True)
        else:
            open(os.path.join(rdir, "FAILED"), "w").write("render failed in 6 kitchens")


if __name__ == "__main__":
    main()

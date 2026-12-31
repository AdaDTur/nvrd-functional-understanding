"""
Export an approved object (embodied/assets/<name>/, real size) as a RoboCasa / MuJoCo object (2026-12-31 pilot,
user: AI2-THOR "is both quite buggy and outdated"; RoboCasa runs on blender09's V100s).

  embodied/assets/<name>/mjcf/model.xml          one body "object": a visual geom PER PART (own material each, so a
                                                 renderer can hide single parts; matc_<k> its plain part colour, since
                                                 MuJoCo fixes material textures when its renderer starts), the convex collision hulls
                                                 of import_review.py (assets/<name>/collision/), a reg_bbox region geom
  embodied/assets/<name>/mjcf/visual/part_<k>.obj  part meshes (with uv) of the hand-drawn split, aligned like
                                                 parts_to_thor.py; texture.png the object's texture
  embodied/assets/<name>/mjcf/collision/hull_<k>.obj
  embodied/assets/<name>/mjcf/parts.json         part names and colours (same order and colours as thor_parts)

glTF is Y-up, MuJoCo Z-up: (x, y, z) -> (x, -z, y); then turned to lie flat (thinnest side down, as AI2-THOR's physics
settled them), centred in x / y and resting on z = 0.
Usage (from nvrd/): venv_3d/bin/python embodied/robocasa/mjcf_export.py [names...]
"""
import glob
import json
import os
import sys

import numpy as np
import trimesh
from PIL import Image

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)  # embodied/
sys.path.insert(0, os.path.join(ROOT, "thor"))
from import_review import SIZES  # noqa: E402
from parts_to_thor import PART_COLOURS  # noqa: E402

Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


def write_obj(path, v, f, uv=None):
    with open(path, "w") as fh:
        fh.writelines(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v)
        if uv is not None:
            fh.writelines(f"vt {a:.6f} {b:.6f}\n" for a, b in uv)
            fh.writelines(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n" for a, b, c in f)
        else:
            fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)


def export(name):
    review = os.path.join(ROOT, "assets", "review", name)
    src = os.path.join(review, "visual_textured.glb")
    if not os.path.isfile(src):
        src = os.path.join(review, "visual.glb")
    whole = trimesh.load(src, force="mesh")
    lo, hi = whole.bounds
    shift = np.array([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])  # image_to_3d.normalize
    scale = SIZES[name.split("__")[0]] / float((hi - lo).max())
    out = os.path.join(ROOT, "assets", name, "mjcf")
    for d in ("visual", "collision"):
        os.makedirs(os.path.join(out, d), exist_ok=True)

    # rest pose: lying flat like the objects AI2-THOR's physics settled (thinnest side down), resting on z = 0
    wv = ((whole.vertices + shift) * scale) @ Z_UP.T
    ext = wv.max(0) - wv.min(0)
    R = np.eye(3)
    if np.argmin(ext) == 1:    # thin along y: turn 90 degrees about x
        R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    elif np.argmin(ext) == 0:  # thin along x: turn 90 degrees about y
        R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    R = R @ Z_UP
    rv = ((whole.vertices + shift) * scale) @ R.T
    lift = np.array([-(rv[:, 0].max() + rv[:, 0].min()) / 2, -(rv[:, 1].max() + rv[:, 1].min()) / 2, -rv[:, 2].min()])
    split = trimesh.load(os.path.join(review, "user_parts", "split.glb"))
    names = [p["name"] for p in json.load(open(os.path.join(review, "user_parts", "parts_names.json")))]
    parts, tex_saved, all_v = [], False, []
    for node in sorted(split.graph.nodes_geometry):
        k = int(node.split("_")[-1])
        m = split.geometry[split.graph[node][1]].copy()
        m.apply_translation(shift)
        m.apply_scale(scale)
        mat = getattr(m.visual, "material", None)
        tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        if tex is not None and not tex_saved:
            Image.fromarray(np.asarray(tex.convert("RGB"))).save(os.path.join(out, "visual", "texture.png"))
            tex_saved = True
        uv = getattr(m.visual, "uv", None)
        uv = uv if uv is not None and len(uv) == len(m.vertices) else None
        v = m.vertices @ R.T + lift
        all_v.append(v)
        i = len(parts)
        write_obj(os.path.join(out, "visual", f"part_{i}.obj"), v, m.faces, uv)
        parts.append({"name": names[k], "colour": list(PART_COLOURS[i % len(PART_COLOURS)]), "split_part": node,
                      "textured": uv is not None})
    if not tex_saved:
        Image.new("RGB", (8, 8), (138, 145, 155)).save(os.path.join(out, "visual", "texture.png"))
    hulls = sorted(glob.glob(os.path.join(ROOT, "assets", name, "collision", "*.obj")))
    for j, h in enumerate(hulls):
        hm = trimesh.load(h, force="mesh")
        write_obj(os.path.join(out, "collision", f"hull_{j}.obj"), hm.vertices @ R.T + lift, hm.faces)
    V = np.vstack(all_v)
    c, half = (V.max(0) + V.min(0)) / 2, (V.max(0) - V.min(0)) / 2

    asset = ['    <texture type="2d" name="tex" file="visual/texture.png"/>']
    vis, col = [], []
    for i, p in enumerate(parts):
        asset.append(f'    <material name="mat_{i}" texture="tex" specular="0.3" shininess="0.2"/>' if p["textured"]
                     else f'    <material name="mat_{i}" rgba="0.54 0.57 0.61 1" specular="0.3" shininess="0.2"/>')
        r_, g_, b_ = (np.array(p["colour"]) / 255.0).round(3)
        asset.append(f'    <material name="matc_{i}" rgba="{r_} {g_} {b_} 1" specular="0.3" shininess="0.2"/>')  # part colour
        asset.append(f'    <mesh file="visual/part_{i}.obj" name="part_{i}_vis"/>')
        vis.append(f'        <geom name="part_{i}" type="mesh" mesh="part_{i}_vis" material="mat_{i}" '
                   f'conaffinity="0" contype="0" group="1" density="100"/>')
    for j in range(len(hulls)):
        asset.append(f'    <mesh file="collision/hull_{j}.obj" name="hull_{j}"/>')
        col.append(f'        <geom mesh="hull_{j}" type="mesh" class="collision"/>')
    xml = f"""<?xml version='1.0' encoding='utf-8'?>
<mujoco model="{name}">
  <asset>
{chr(10).join(asset)}
  </asset>
  <default>
    <default class="region"><geom group="1" conaffinity="0" contype="0" rgba="0 1 0 0"/></default>
    <default class="collision"><geom group="0" rgba="0.5 0 0 0.5" density="500.0" solimp="0.998 0.998 0.001" solref="0.001 1" friction="0.95 0.3 0.1"/></default>
  </default>
  <worldbody>
    <body>
      <body name="object">
{chr(10).join(vis)}
        <geom class="region" name="reg_bbox" type="box" pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" size="{half[0]:.5f} {half[1]:.5f} {half[2]:.5f}"/>
{chr(10).join(col)}
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    open(os.path.join(out, "model.xml"), "w").write(xml)
    json.dump({"object": name, "parts": parts}, open(os.path.join(out, "parts.json"), "w"), indent=1)
    print(f"{name}: {len(parts)} parts, {len(hulls)} hulls, size {np.round(2 * half, 3).tolist()} m", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        export(n)

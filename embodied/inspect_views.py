"""
The agent's Inspect action, rendered offline from an asset's visual.glb.

Inspect = the held object rotates in front of a fixed camera through a FIXED list of poses (the same
for every object and every model), and the agent receives one contact-sheet image of all the views.
INSPECT_POSES is the canonical pose list: the AI2-THOR version should replay the same rotations with
RotateHeldObject, and the web viewer replays them as its Inspect animation.

Pose convention: object rotation R = Rx(pitch) @ Ry(yaw) about the object's bounding-box centre
(yaw spins it about its vertical axis, then pitch tilts it toward/away from the camera), viewed by a
camera on the +z axis looking at the centre. Matches three.js Euler(pitch, yaw, 0, "XYZ").

Usage (from nvrd/): PYOPENGL_PLATFORM=egl venv_3d/bin/python embodied/inspect_views.py pump
Output: embodied/assets/<id>/inspect_sheet.png + embodied/inspect_poses.json
"""
import json
import math
import os
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.realpath(__file__))

INSPECT_POSES = (
    [{"name": f"turn {yaw}°", "yaw": yaw, "pitch": 15} for yaw in range(0, 360, 45)]
    + [{"name": "top", "yaw": 0, "pitch": 90}, {"name": "bottom", "yaw": 0, "pitch": -90}]
)
TILE = 384
COLS = 5


def rot(pitch_deg: float, yaw_deg: float) -> np.ndarray:
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    m = np.eye(4)
    m[:3, :3] = rx @ ry
    return m


def main():
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyrender
    obj_id = sys.argv[1]
    out_dir = os.path.join(HERE, "assets", obj_id)
    mesh = trimesh.load(os.path.join(out_dir, "visual.glb"), force="mesh")
    center = mesh.bounds.mean(axis=0)
    mesh.apply_translation(-center)  # rotate about the bounding-box centre
    radius = float(np.linalg.norm(mesh.extents)) * 1.7  # half-diagonal must fit tan(17.5°) of a 35° view

    scene = pyrender.Scene(bg_color=[1, 1, 1, 1], ambient_light=[0.4, 0.4, 0.4])
    textured = getattr(mesh.visual, "kind", None) == "texture"
    node = scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=True) if textured else pyrender.Mesh.from_trimesh(
        mesh, material=pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.5, 0.53, 0.58, 1]), smooth=True))
    cam_pose = np.eye(4)
    cam_pose[2, 3] = radius
    scene.add(pyrender.PerspectiveCamera(yfov=math.radians(35)), pose=cam_pose)
    light = np.eye(4)
    light[:3, :3] = rot(-30, 20)[:3, :3]
    scene.add(pyrender.DirectionalLight(intensity=2.4), pose=light)
    r = pyrender.OffscreenRenderer(TILE, TILE)

    rows = math.ceil(len(INSPECT_POSES) / COLS)
    label_h = 30
    sheet = Image.new("RGB", (COLS * TILE, rows * (TILE + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for i, pose in enumerate(INSPECT_POSES):
        scene.set_pose(node, rot(pose["pitch"], pose["yaw"]))
        color, depth = r.render(scene)
        color = color.copy()
        color[depth == 0] = 255
        x, y = (i % COLS) * TILE, (i // COLS) * (TILE + label_h)
        sheet.paste(Image.fromarray(color), (x, y + label_h))
        draw.text((x + 10, y + 5), f"{i + 1}. {pose['name']}", fill=(40, 48, 58), font=font)
    r.delete()
    sheet.save(os.path.join(out_dir, "inspect_sheet.png"))
    with open(os.path.join(HERE, "inspect_poses.json"), "w") as f:
        json.dump({"convention": "R = Rx(pitch) @ Ry(yaw), degrees, about bbox centre; camera on +z",
                   "poses": INSPECT_POSES}, f, indent=2)
    print("saved", os.path.join(out_dir, "inspect_sheet.png"))


if __name__ == "__main__":
    main()

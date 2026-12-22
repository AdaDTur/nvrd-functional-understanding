"""
Step 5: embodied/assets/<id>/visual.glb (+ collision/hull_*.obj) -> an AI2-THOR runtime asset, without
Blender. Writes embodied/assets/<id>/thor/<id>.json plus albedo.png / normal.png next to it, in the
dict shape objathor's CreateRuntimeAsset expects (name, vertices, triangles, normals, uvs,
texture paths, colliders, visibilityPoints, physicalProperties).

Axes: glTF is right-handed y-up; Unity is left-handed y-up. Like objathor's mirror step, flip x on
every position/normal and reverse each triangle's winding so faces still point outward. glTF UVs
start at the top-left, but trimesh already converts them to bottom-left (Unity's convention) on
load, so they are passed through unchanged (an extra flip scrambled the texture).

Usage (from nvrd/): venv_thor/bin/python embodied/thor/glb_to_thor.py pump --mass_kg 0.4
"""
import argparse
import glob
import json
import os

import numpy as np
import trimesh
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # embodied/


def to_unity(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float).copy()
    v[:, 0] *= -1
    return v


def vec_list(a: np.ndarray) -> list:
    return [dict(x=float(x), y=float(y), z=float(z)) for x, y, z in a]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object_id")
    ap.add_argument("--mass_kg", type=float, default=0.5)
    ap.add_argument("--n_visibility_points", type=int, default=64)
    args = ap.parse_args()

    src = os.path.join(ROOT, "assets", args.object_id)
    out = os.path.join(src, "thor")
    os.makedirs(out, exist_ok=True)
    mesh = trimesh.load(os.path.join(src, "visual.glb"), force="mesh")
    # Origin at the bounding-box centre: THOR rotates a held object about its origin, and visual.glb
    # rests its lowest point on y=0, so a 90-degree inspect tilt swung the object down out of view.
    offset = -mesh.bounds.mean(axis=0)
    mesh.apply_translation(offset)

    # Per-vertex attributes; split UV seams aren't needed since trimesh already keeps one uv per vertex.
    verts = to_unity(mesh.vertices)
    normals = to_unity(mesh.vertex_normals)
    tris = mesh.faces[:, ::-1]  # reverse winding after the mirror

    uv = getattr(mesh.visual, "uv", None)
    if uv is not None and len(uv) == len(mesh.vertices):
        uvs = [dict(x=float(u), y=float(v)) for u, v in uv]  # trimesh already converted glTF's top-left v
        tex = mesh.visual.material.baseColorTexture if hasattr(mesh.visual.material, "baseColorTexture") \
            else mesh.visual.material.image
        Image.fromarray(np.asarray(tex.convert("RGB"))).save(os.path.join(out, "albedo.png"))
    else:  # untextured: flat grey albedo, zero uvs
        uvs = [dict(x=0.0, y=0.0)] * len(verts)
        Image.new("RGB", (8, 8), (138, 145, 155)).save(os.path.join(out, "albedo.png"))
    Image.new("RGB", (8, 8), (128, 128, 255)).save(os.path.join(out, "normal.png"))  # flat normal map

    colliders = []
    for f in sorted(glob.glob(os.path.join(src, "collision", "hull_*.obj"))):
        h = trimesh.load(f, force="mesh")
        h.apply_translation(offset)  # same recentring as the visual mesh
        colliders.append({"vertices": vec_list(to_unity(h.vertices)),
                          "triangles": h.faces[:, ::-1].reshape(-1).tolist()})

    # Visibility points: THOR raycasts to these to decide whether the agent can see the object.
    pts, _ = trimesh.sample.sample_surface_even(mesh, args.n_visibility_points, seed=0)

    asset = {
        "name": args.object_id,
        "receptacleCandidate": False,
        "albedoTexturePath": os.path.join(out, "albedo.png"),
        "normalTexturePath": os.path.join(out, "normal.png"),
        "vertices": vec_list(verts),
        "triangles": tris.reshape(-1).tolist(),
        "normals": vec_list(normals),
        "uvs": uvs,
        "colliders": colliders,
        "visibilityPoints": vec_list(to_unity(pts)),
        "physicalProperties": {"mass": args.mass_kg, "drag": 0, "angularDrag": 0.05,
                               "useGravity": True, "isKinematic": False},
        "halfExtents": {k: float(v) / 2 for k, v in zip("xyz", mesh.extents)},  # for placing it on surfaces
        "annotations": {"objectType": "Undefined", "primaryProperty": "CanPickup",
                        "secondaryProperties": []},
    }
    with open(os.path.join(out, f"{args.object_id}.json"), "w") as f:
        json.dump(asset, f)
    print(f"{args.object_id}: {len(verts)} verts, {len(tris)} tris, {len(colliders)} colliders, "
          f"{len(pts)} visibility points -> {out}")


if __name__ == "__main__":
    main()

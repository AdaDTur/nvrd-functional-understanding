"""
Bring the approved review meshes (embodied/assets/review/<name>/, unit-size, textured) into AI2-THOR (2026-12-21).

Approved: mesh_qa.json verdict "ok" or "minor", or accepted_by_user. For each such <name>
(<id>__original__0, <id>__canonical__0, <id>__<pert>__<k>):
  stage A (venv_3d):  embodied/assets/<name>/visual.glb   the textured mesh scaled to the object's real size
                                                          (SIZES, longest side; perturbed versions use their object's)
                      embodied/assets/<name>/collision/   convex hulls (image_to_3d.collision_hulls, CoACD)
                      embodied/assets/<name>/asset.json   size, mass, source
  stage B (venv_thor): thor/glb_to_thor.py <name> --mass_kg (MASSES)  ->  embodied/assets/<name>/thor/<name>.json
Usage (from nvrd/):
  venv_3d/bin/python embodied/thor/import_review.py prepare [names...]
  venv_thor/bin/python embodied/thor/import_review.py convert [names...]
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)  # embodied/
REVIEW = os.path.join(ROOT, "assets", "review")
NVRD = os.path.dirname(ROOT)

# longest side in metres and mass in kg, for an everyday version of each tool (estimates)
SIZES = {"comb_hair": 0.19, "cut_food": 0.28, "dig_soil": 0.30, "hammer_nail": 0.30, "insert_screw": 0.22,
         "peel_vegetable": 0.16, "roll_dough": 0.42, "scoop_stir_soup": 0.30, "snip_stems": 0.20,
         "squeeze_juice": 0.16, "water_plant": 0.42}
MASSES = {"comb_hair": 0.03, "cut_food": 0.2, "dig_soil": 0.25, "hammer_nail": 0.6, "insert_screw": 0.15,
          "peel_vegetable": 0.06, "roll_dough": 0.5, "scoop_stir_soup": 0.15, "snip_stems": 0.2,
          "squeeze_juice": 0.3, "water_plant": 0.6}


def approved(names=None):
    qa = json.load(open(os.path.join(REVIEW, "mesh_qa.json")))
    out = []
    for n in sorted(names or os.listdir(REVIEW)):
        if not os.path.isdir(os.path.join(REVIEW, n)) or n.split("__")[0] not in SIZES:
            continue
        v = qa.get(n, {})
        if v.get("verdict") in ("ok", "minor") or v.get("accepted_by_user"):
            out.append(n)
    return out


def prepare(names):
    import trimesh
    sys.path.insert(0, ROOT)
    import image_to_3d as i3d
    for n in approved(names):
        oid = n.split("__")[0]
        src = os.path.join(REVIEW, n, "visual_textured.glb")
        if not os.path.isfile(src):
            src = os.path.join(REVIEW, n, "visual.glb")
        d = os.path.join(ROOT, "assets", n)
        os.makedirs(os.path.join(d, "collision"), exist_ok=True)
        mesh = i3d.normalize(trimesh.load(src, force="mesh"), SIZES[oid])
        mesh.export(os.path.join(d, "visual.glb"))
        hulls = i3d.collision_hulls(mesh, 16)
        for f in os.listdir(os.path.join(d, "collision")):
            os.remove(os.path.join(d, "collision", f))
        for i, h in enumerate(hulls):
            h.export(os.path.join(d, "collision", f"hull_{i:02d}.obj"))
        json.dump({"object_id": n, "source_mesh": os.path.relpath(src, NVRD), "size_m_longest_side": SIZES[oid],
                   "extents_m": mesh.extents.round(4).tolist(), "mass_kg": MASSES[oid], "collision_hulls": len(hulls),
                   "faces": len(mesh.faces), "textured": src.endswith("_textured.glb")},
                  open(os.path.join(d, "asset.json"), "w"), indent=2)
        print(f"{n}: {SIZES[oid]} m, {len(hulls)} hulls", flush=True)


def convert(names):
    for n in approved(names):
        if not os.path.isfile(os.path.join(ROOT, "assets", n, "visual.glb")):
            continue
        r = subprocess.run([sys.executable, os.path.join(HERE, "glb_to_thor.py"), n,
                            "--mass_kg", str(MASSES[n.split("__")[0]])], capture_output=True, text=True)
        print(f"{n}: {'ok' if r.returncode == 0 else 'FAILED ' + r.stderr[-300:]}", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "convert": convert}[sys.argv[1]](sys.argv[2:] or None)

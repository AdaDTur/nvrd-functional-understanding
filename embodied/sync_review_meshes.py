"""
Copy the finished review meshes (embodied/assets/review/<name>/visual_textured.glb from batch_textures.py if present,
else visual.glb from batch_shapes.py) to the perturbation
study site as prolific-novel-concepts/perturbation-study/meshes/<name>.glb, and write meshes.json (the list of
available names) for review.html. Safe to rerun while the batch is still going.
Usage (from nvrd/): python3 embodied/sync_review_meshes.py
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.realpath(__file__))
SRC = os.path.join(HERE, "assets", "review")
SITE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "prolific-novel-concepts", "perturbation-study")
DST = os.path.join(SITE, "meshes")

os.makedirs(DST, exist_ok=True)
# objects dropped from the project (excluded_objects.json; 2026-12-29: squeeze_juice): not listed, their copies on the
# site removed; the originals under assets/ stay
EXCLUDED = json.load(open(os.path.join(HERE, "excluded_objects.json")))
kept = [n for n in sorted(os.listdir(SRC)) if n.split("__")[0] not in EXCLUDED]
for d in (DST, os.path.join(DST, "parts")):
    for f in os.listdir(d) if os.path.isdir(d) else []:
        if f.endswith(".glb") and f.split("__")[0] in EXCLUDED:
            os.remove(os.path.join(d, f))
names = []
for name in kept:
    f = os.path.join(SRC, name, "visual_textured.glb")  # textured (batch_textures.py) when available
    if not os.path.isfile(f):
        f = os.path.join(SRC, name, "visual.glb")
    if not os.path.isfile(f):
        continue
    out = os.path.join(DST, f"{name}.glb")
    if not os.path.isfile(out) or os.path.getmtime(out) < os.path.getmtime(f):
        shutil.copy2(f, out)
    names.append(name)
json.dump(names, open(os.path.join(SITE, "meshes.json"), "w"), indent=0)
print(f"{len(names)} meshes -> {DST}")

# part-level meshes (2026-12-18/19) -> site meshes/parts/<name>__{completed,split}.glb and meshes/parts.json
#   {name: {"completed": {parts: [...]} | null, "split": {parts: [...], source} | null}}
#   completed  X-Part closed parts (part_decompose.py: <name>/parts/parts_completed.glb)
#   split      the hand-drawn regions (regions_to_parts.py: <name>/user_parts/split.glb) when present,
#              else X-Part's split of the original surface (<name>/parts/parts_split.glb)
PDST = os.path.join(DST, "parts")
os.makedirs(PDST, exist_ok=True)
index = {}


import datetime


def stamp(f):  # when this version's mesh was last made (the review page flags verdicts given on an older one)
    return datetime.datetime.utcfromtimestamp(os.path.getmtime(f)).strftime("%Y-%m-%dT%H:%M:%SZ")


def copy(src, name, mode):
    out = os.path.join(PDST, f"{name}__{mode}.glb")
    if not os.path.isfile(out) or os.path.getmtime(out) < os.path.getmtime(src):
        shutil.copy2(src, out)


for name in kept:
    xp, up = os.path.join(SRC, name, "parts"), os.path.join(SRC, name, "user_parts")
    entry = {"completed": None, "split": None}
    if os.path.isfile(os.path.join(xp, "parts_completed.glb")):
        pj = json.load(open(os.path.join(xp, "parts.json")))
        copy(os.path.join(xp, "parts_completed.glb"), name, "completed")
        entry["completed"] = {"source": "X-Part", "updated": stamp(os.path.join(xp, "parts_completed.glb")), "parts": [{"part": p["part"], "name": p.get("name"),
                              "surface_share": p["surface_share"]} for p in pj["parts"]]}
    if os.path.isfile(os.path.join(up, "split.glb")):
        pj = json.load(open(os.path.join(up, "parts.json")))
        copy(os.path.join(up, "split.glb"), name, "split")
        entry["split"] = {"source": "hand-drawn regions", "updated": stamp(os.path.join(up, "split.glb")),
                          "parts": pj["parts"]}
    elif os.path.isfile(os.path.join(xp, "parts_split.glb")):
        pj = json.load(open(os.path.join(xp, "parts.json")))
        copy(os.path.join(xp, "parts_split.glb"), name, "split")
        entry["split"] = {"source": "X-Part", "updated": stamp(os.path.join(xp, "parts_split.glb")), "parts": [{"part": p["part"], "name": p.get("name"),
                          "surface_share": p["surface_share"]} for p in pj["parts"]]}
    if entry["completed"] or entry["split"]:
        index[name] = entry
json.dump(index, open(os.path.join(DST, "parts.json"), "w"), indent=1)
print(f"{len(index)} objects with part-level meshes -> {PDST}")

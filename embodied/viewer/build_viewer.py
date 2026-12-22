"""
Assemble the files the object viewer page (index.html) loads, for every object given.

For each id: copies embodied/assets/<id>/ outputs into viewer/objects/<id>/ (source.png,
model.b64.txt = visual.glb as base64 text, because the artifact host does not serve .glb,
turntable.mp4, inspect_sheet.png, inspect_sheet_thor.png, scene_view.png) and writes
viewer/objects.json, which drives the page's object dropdown.

Usage (from nvrd/): python3 embodied/viewer/build_viewer.py pump_air comb_hair
Then republish viewer/index.html with every file under viewer/objects/ (the command prints the list).
"""
import base64
import json
import os
import shutil
import sys

EMB = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
VIEW = os.path.join(EMB, "viewer")
GUIDED = os.path.join(os.path.dirname(EMB), "affordance-test", "code", "image_generation")


def task_for(oid: str) -> str:
    sys.path.insert(0, GUIDED)
    src = open(os.path.join(GUIDED, "generate_affordance_guided.py")).read()
    start = src.index("SCENARIOS = {")
    block = src[start:src.index("\n}\n", start) + 3]
    ns = {}
    exec(block, ns)
    return ns["SCENARIOS"].get(oid, (oid.replace("_", " "),))[0]


def main():
    ids = sys.argv[1:] or sys.exit("give object ids, e.g. pump_air comb_hair")
    objs, files = [], {}
    for oid in ids:
        a = os.path.join(EMB, "assets", oid)
        info = json.load(open(os.path.join(a, "asset.json")))
        out = os.path.join(VIEW, "objects", oid)
        os.makedirs(out, exist_ok=True)
        pairs = {"source.png": info["source_image"], "turntable.mp4": os.path.join(a, "turntable.mp4"),
                 "inspect_sheet.png": os.path.join(a, "inspect_sheet.png"),
                 "inspect_sheet_thor.png": os.path.join(a, "thor", "inspect_sheet_thor.png"),
                 "scene_view.png": os.path.join(a, "thor", "scene_view.png")}
        for name, src in pairs.items():
            shutil.copyfile(src, os.path.join(out, name))
        with open(os.path.join(a, "visual.glb"), "rb") as f, open(os.path.join(out, "model.b64.txt"), "w") as g:
            g.write(base64.b64encode(f.read()).decode())
        for name in list(pairs) + ["model.b64.txt"]:
            files[f"objects/{oid}/{name}"] = os.path.join(out, name)
        objs.append({"id": oid, "hash": oid.replace("_", "-"), "task": task_for(oid),
                     "stats": {k: info[k] for k in ("size_m_longest_side", "extents_m", "faces", "watertight",
                                                     "collision_hulls", "generator", "seed")}})
    with open(os.path.join(VIEW, "objects.json"), "w") as f:
        json.dump(objs, f, indent=2)
    files["objects.json"] = os.path.join(VIEW, "objects.json")
    print(json.dumps(files))


if __name__ == "__main__":
    main()

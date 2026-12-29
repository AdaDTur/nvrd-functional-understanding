"""
Items for the part-regions drawing page (prolific-novel-concepts/perturbation-study/regions.html), 2026-12-19:
every image whose 3D mesh is on the review page, i.e. per object
  canonical   the standard tool (generate_canonical.py)         -> mesh review/<id>__canonical__0
  original    the novel object, level 0                          -> mesh review/<id>__original__0
  deform / add / remove   the adjudicated level of each sequence (if >= 1) -> mesh review/<id>__<pert>__<k>
(2026-12-21: shape deformation and part addition added after adjudication round 3).
Writes perturbation-study/images/canonical/<id>.jpg (512 px, the other images already exist) and
perturbation-study/regions_items.json [{key, object, kind, level, label, image, task, suggest: [part names]}]; the
suggested names come from the vision model (embodied/vlm_parts.py's naming prompt; kept from the previous run unless
--refresh).
Usage (from nvrd/affordance-test/): OPENROUTER_API_KEY=... ../venv/bin/python code/study_assets/build_regions_items.py
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # affordance-test
sys.path.insert(0, os.path.join(HERE, "code", "image_generation"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "embodied"))
from generate_affordance_guided import SCENARIOS  # noqa: E402
from build_perturbation_study import save_jpg, STUDY  # noqa: E402
import vlm_parts  # noqa: E402

DATA = os.path.join(HERE, "data")


def main():
    adj = json.load(open(os.path.join(STUDY, "adjudication_results.json")))["sequences"]
    out_p = os.path.join(STUDY, "regions_items.json")
    old = {it["key"]: it for it in json.load(open(out_p))} if os.path.isfile(out_p) else {}
    os.makedirs(os.path.join(STUDY, "images", "canonical"), exist_ok=True)
    excluded = json.load(open(os.path.join(os.path.dirname(HERE), "embodied", "excluded_objects.json")))
    items = []
    for oid in sorted(d for d in os.listdir(DATA) if d in SCENARIOS and d not in excluded and os.path.isfile(os.path.join(DATA, d, f"{d}.png"))):
        task = SCENARIOS[oid][0]
        can = os.path.join(DATA, oid, "canonical", "canonical.png")
        if os.path.isfile(can):
            save_jpg(can, os.path.join(STUDY, "images", "canonical", f"{oid}.jpg"))
            items.append({"key": f"{oid}__canonical__0", "object": oid, "kind": "canonical", "level": 0,
                          "label": "canonical (standard tool)", "image": f"images/canonical/{oid}.jpg", "src": can})
        items.append({"key": f"{oid}__original__0", "object": oid, "kind": "original", "level": 0,
                      "label": "novel object (level 0)", "image": f"images/{oid}__original__0.jpg",
                      "src": os.path.join(DATA, oid, f"{oid}.png")})
        n0 = len(items)
        for pert, name in (("deform", "shape deformation"), ("add", "part addition"), ("remove", "part removal")):
            k = (adj.get(f"{oid}/{pert}") or {}).get("final", 0)
            if k and k >= 1:  # level 0 = the novel object itself, already listed
                items.append({"key": f"{oid}__{pert}__{k}", "object": oid, "kind": pert, "level": k,
                              "label": f"{name}, level {k} (selected)", "image": f"images/{oid}__{pert}__{k}.jpg",
                              "src": os.path.join(DATA, oid, pert, f"{k}.png")})
        for it in items[n0 - 2:]:
            it["task"] = task

    def suggest(it):
        if it["key"] in old and old[it["key"]].get("suggest") and "--refresh" not in sys.argv:
            return old[it["key"]]["suggest"]
        try:
            parts = vlm_parts.ask_json(open(it["src"], "rb").read(),
                                       vlm_parts.NAME_PROMPT.format(task=it["task"]))["parts"]
            return [p["name"] for p in parts][:6]
        except Exception as e:  # noqa: BLE001
            print(f"{it['key']}: no suggestions ({e})", flush=True)
            return []
    with ThreadPoolExecutor(8) as ex:
        for it, s in zip(items, ex.map(suggest, items)):
            it["suggest"] = s
    for it in items:
        it.pop("src")
    json.dump(items, open(out_p, "w"), indent=1)
    print(f"{len(items)} items -> {out_p}")
    for it in items:
        print(f"  {it['key']:32s} {', '.join(it['suggest'])}")


if __name__ == "__main__":
    main()

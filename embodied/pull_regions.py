"""
Pick up hand-drawn part regions from the study sheet and turn them into part splits (2026-12-19).

  python3 embodied/pull_regions.py <sheet.xlsx> [--all]   (--all: reprocess every item, e.g. after a pipeline change)
<sheet.xlsx>: the "Affordance Study Responses" sheet exported as .xlsx (all tabs). Every saved row with
"study": "part_regions" is read; per item (regions_items.json key, or <object>__original__0 for saves made before
items existed) the NEWEST save is kept. An item is processed again only if its newest save is newer than the one in
embodied/assets/review/<item>/user_parts/regions.json: regions_to_parts.py (venv_part, CPU, ~25 s per item), then
sync_review_meshes.py puts the splits into the review page's part viewer. Also writes the newest save per item to
perturbation-study/regions_saved.json for the drawing page, and the newest part-mesh verdicts (Good / Needs fix, from
the review page's part viewer) to perturbation-study/part_verdicts.json, printing the ones that need fixing.
3D paint (2026-12-22): the newest "part_paint" save per item (strokes brushed in the part viewer) goes to
embodied/assets/review/<item>/user_parts/paint.json (regions_to_parts.py fixes those faces to the painted part) and to
perturbation-study/part_paint_saved.json; an item whose paint is newer than its paint.json is processed again.
"""
import html
import json
import os
import re
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.realpath(__file__))
NVRD = os.path.dirname(HERE)
EXCLUDED = json.load(open(os.path.join(HERE, "excluded_objects.json")))  # objects dropped from the project


def saves(xlsx, study="part_regions"):
    xml = zipfile.ZipFile(xlsx).read("xl/sharedStrings.xml").decode()
    for raw in re.findall(r"<si>(.*?)</si>", xml, re.S):
        s = html.unescape(re.sub(r"<[^>]+>", "", raw))
        if f'"{study}"' not in s:
            continue
        d = json.loads(s)
        d = d.get("results", d)
        if (d.get("item") or d.get("object") or "").split("__")[0] not in EXCLUDED:
            yield d


def verdicts(xlsx):
    """newest part-mesh verdict per item and version (review page part viewer, group part-mesh-review): written to
    perturbation-study/part_verdicts.json (the page shows them on any browser) and
    embodied/assets/review/part_mesh_verdicts.json; prints the ones that need fixing"""
    newest = {}
    for r in saves(xlsx, "part_mesh_review"):
        k = f"{r['item']}|{r['version']}"
        if k not in newest or r["at"] > newest[k]["at"]:
            newest[k] = r
    keep = {k: {f: v.get(f) for f in ("verdict", "note", "at", "mesh_updated", "source", "participant_id")}
            for k, v in sorted(newest.items())}
    # flags set outside the page (embodied/assets/review/part_mesh_flags.json, same fields), unless a newer verdict
    # from the page exists for that item and version
    fl = os.path.join(HERE, "assets", "review", "part_mesh_flags.json")
    for k, v in (json.load(open(fl)) if os.path.isfile(fl) else {}).items():
        if k not in keep or keep[k]["at"] < v["at"]:
            keep[k] = v
    keep = dict(sorted(keep.items()))
    site = os.path.join(os.path.dirname(NVRD), "prolific-novel-concepts", "perturbation-study", "part_verdicts.json")
    json.dump(keep, open(site, "w"), indent=1)
    json.dump(keep, open(os.path.join(HERE, "assets", "review", "part_mesh_verdicts.json"), "w"), indent=1)
    # a "needs fix" given for an earlier mesh than the current one counts as awaiting re-review (as on the page)
    idx = json.load(open(os.path.join(os.path.dirname(site), "meshes", "parts.json")))
    def stale(k, v):
        item, ver = k.split("|")
        cur = ((idx.get(item) or {}).get(ver) or {}).get("updated")
        return bool(v.get("mesh_updated") and cur and v["mesh_updated"] < cur)
    good = sum(v["verdict"] == "good" for v in keep.values())
    fix = [k for k, v in keep.items() if v["verdict"] == "needs_fix" and not stale(k, v)]
    rereview = [k for k, v in keep.items() if v["verdict"] == "needs_fix" and stale(k, v)]
    print(f"verdicts: {good} good, {len(fix)} need fixing, {len(rereview)} regenerated and awaiting re-review")
    for k in fix:
        print(f"  NEEDS FIX {k}: {keep[k].get('note') or '(no note)'}")
    for k in rereview:
        print(f"  regenerated, awaiting re-review: {k}")


def main():
    newest = {}
    for r in saves(sys.argv[1]):
        item = r.get("item") or f"{r['object']}__original__0"
        if item not in newest or r["saved_at"] > newest[item]["saved_at"]:
            newest[item] = r
    print(f"{len(newest)} items with saved regions")
    # the newest save per item, for the drawing page: it loads these when the browser has no local copy and marks the
    # items as saved (so saves made elsewhere, or on the page before items existed, show up under the right image)
    site = os.path.join(os.path.dirname(NVRD), "prolific-novel-concepts", "perturbation-study", "regions_saved.json")
    json.dump({k: {"saved_at": r["saved_at"], "participant_id": r.get("participant_id"), "regions": r["regions"]}
               for k, r in sorted(newest.items())}, open(site, "w"), indent=1)
    force = "--all" in sys.argv  # reprocess every item (e.g. after a pipeline change)
    paint = {}
    for r in saves(sys.argv[1], "part_paint"):
        if r["item"] not in paint or r["saved_at"] > paint[r["item"]]["saved_at"]:
            paint[r["item"]] = r
    json.dump({k: {"saved_at": r["saved_at"], "strokes": r["strokes"]} for k, r in sorted(paint.items())},
              open(os.path.join(os.path.dirname(site), "part_paint_saved.json"), "w"))
    painted = set()
    for item, r in sorted(paint.items()):
        pp = os.path.join(HERE, "assets", "review", item, "user_parts", "paint.json")
        if os.path.isfile(pp) and json.load(open(pp)).get("saved_at", "") >= r["saved_at"]:
            continue
        if not os.path.isdir(os.path.dirname(pp)):
            print(f"  {item}: paint saved but the item has no regions yet; skipped")
            continue
        json.dump(r, open(pp, "w"), indent=1)
        painted.add(item)
        print(f"  {item}: new paint ({len(r['strokes'])} strokes, {r['saved_at']})")
    todo = []
    for item, r in sorted(newest.items()):
        d = os.path.join(HERE, "assets", "review", item, "user_parts")
        old = os.path.join(d, "regions.json")
        if not force and item not in painted and os.path.isfile(old) and \
                json.load(open(old)).get("saved_at", "") >= r["saved_at"]:
            print(f"  {item}: unchanged ({r['saved_at']})")
            continue
        os.makedirs(d, exist_ok=True)
        json.dump(r, open(old, "w"), indent=1)
        todo.append(item)

    def run(item):  # one process per item, up to 4 at a time
        old = os.path.join(HERE, "assets", "review", item, "user_parts", "regions.json")
        res = subprocess.run([os.path.join(NVRD, "venv_part", "bin", "python"), os.path.join(HERE, "regions_to_parts.py"),
                              old, f"review/{item}"], capture_output=True, text=True)
        lines = [l for l in res.stdout.splitlines() if "surface" in l or "paint:" in l]
        return item, res.returncode == 0, lines or res.stderr.splitlines()[-6:]
    from concurrent.futures import ThreadPoolExecutor
    done = 0
    with ThreadPoolExecutor(4) as ex:
        for item, ok, lines in ex.map(run, todo):
            print(f"  {item}: {'ok' if ok else 'FAILED'}", flush=True)
            print("\n".join("    " + l.strip() for l in lines), flush=True)
            done += ok
    subprocess.run([sys.executable, os.path.join(HERE, "sync_review_meshes.py")])
    verdicts(sys.argv[1])
    print(f"processed {done} item(s)")


if __name__ == "__main__":
    main()

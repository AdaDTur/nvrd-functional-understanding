"""
Tool-selection experiment v2 (2026-12-22): factorial conditions over the targets whose part split was rated Good.

One episode: a request for one task, the TARGET (a version of the tool made for that task) on a surface with:
  n_distractors      0, 2 or 4 objects made for OTHER tasks
  distractor_type    familiar = the canonical (standard) tools of other tasks
                     novel    = the novel objects (level 0 originals) of other tasks; never another version of
                                the target's own object
                     mixed    = half familiar, half novel (n=2: 1 + 1; n=4: 2 + 2)
                     (none when n_distractors = 0)
  canonical_present  whether the target task's own canonical tool is also on the surface (not a distractor: it is
                     made for the task; it does not count toward n_distractors). Not varied when the target IS the
                     canonical.
  inspect            forced inspection. static runs: the model also gets each object's 10-view inspection sheet
                     (env.inspect, the same views as the embodied inspect action). embodied runs: "done" is refused
                     until every object on the surface has been picked up and inspected.
The model may also answer that none of the objects would do (static: ANSWER: NONE; embodied: done holding nothing).
Scoring (analysis): chose the target; chose the canonical; chose a distractor; chose none.

Matched layouts: within a target and seed, the distractor TASKS are fixed (the first n of 4 sampled tasks), as are the
house and which of them are novel in the mixed condition; inspect on/off share the same layout (layout_id), so a
static run renders it once and asks twice.
Targets: items whose split is "good" in assets/review/part_mesh_verdicts.json (a regenerated item awaiting re-review
counts as not good). Distractors and canonicals: any imported mesh.
Distractor tasks never overlap the target task (OVERLAP, as in v1).

Usage (from nvrd/): python3 embodied/episodes/build_selection_v2.py [--seeds 1] [--out embodied/episodes/selection_v2.json]
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
from build_selection_episodes import OBJECTS, OVERLAP, ROOT, SCENARIOS, imported  # noqa: E402


def good_targets():
    v = json.load(open(os.path.join(ROOT, "assets", "review", "part_mesh_verdicts.json")))
    return sorted(k.split("|")[0] for k, x in v.items() if k.endswith("|split") and x.get("verdict") == "good"
                  and not x.get("stale"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--targets", default="", help="comma-separated items (default: the Good-rated splits)")
    ap.add_argument("--out", default=os.path.join(HERE, "selection_v2.json"))
    args = ap.parse_args()
    targets = args.targets.split(",") if args.targets else good_targets()
    episodes = []
    for target in targets:
        oid, version, level = target.split("__")
        tv = version if version in ("canonical", "original") else f"{version}{level}"
        task = SCENARIOS[oid][0]
        canonical = f"{oid}__canonical__0"
        pool = [o for o in OBJECTS if o != oid and o not in OVERLAP.get(oid, set())]
        for seed in range(1, args.seeds + 1):
            rng = random.Random(f"v2-{oid}-{seed}")  # per TASK and seed: every version of a task shares it
            others = rng.sample(pool, 4)
            house = rng.randrange(0, 500)
            novel_in_mixed = {2: {others[0]}, 4: set(rng.sample(others, 2))}
            for n in (0, 2, 4):
                for dt in (("none",) if n == 0 else ("familiar", "novel", "mixed")):
                    dis = []
                    for o in others[:n]:
                        nov = dt == "novel" or (dt == "mixed" and o in novel_in_mixed[n])
                        dis.append(f"{o}__{'original' if nov else 'canonical'}__0")
                    for canon in ((False,) if version == "canonical" else (False, True)):
                        cands = [target] + dis + ([canonical] if canon else [])
                        layout_id = f"{target}__n{n}_{dt}__canon{int(canon)}__s{seed}"
                        for insp in (False, True):
                            ep = {"id": f"{layout_id}__insp{int(insp)}", "layout_id": layout_id, "task_id": oid,
                                  "task": f"I need a tool for {task}. Find it, pick it up, and say done.",
                                  "task_phrase": task, "target": target, "target_version": tv,
                                  "n_distractors": n, "distractor_type": dt, "canonical_present": canon,
                                  "inspect": insp, "candidates": cands, "canonical": canonical,
                                  "distractor_tasks": others[:n], "house": house, "seed": seed, "allow_none": True,
                                  "keep_items": [], "placement": {"inset_m": 0.08, "min_gap_m": 0.06},
                                  "start_dist": [0.5, 1.0]}
                            missing = [c for c in cands if not imported(c)]
                            if missing:
                                ep["missing"] = missing
                            episodes.append(ep)
    json.dump(episodes, open(args.out, "w"), indent=1)
    ready = sum("missing" not in e for e in episodes)
    print(f"{len(targets)} targets, {len(episodes)} episodes ({len({e['layout_id'] for e in episodes})} layouts) "
          f"-> {args.out}  ({ready} with every asset imported)")


if __name__ == "__main__":
    main()

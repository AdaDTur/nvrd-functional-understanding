"""
Episode list for the tool-selection experiment in AI2-THOR (2026-12-21; env: embodied/thor/env.py, agent: thor/agent.py).

One episode: a request for one task ("I need a tool for <task>. Find it, pick it up, and say done."), five objects on
a surface in a ProcTHOR house: the TARGET (made for that task) and 4 DISTRACTORS (made for other tasks).
Factors:
  target version     canonical (the standard tool; baseline), original (the novel object, level 0), and the novel
                     object at its adjudicated level of deform / add / remove (adjudication_results.json; a level of 0
                     is the original itself and is skipped)
  distractor type    canonical (4 standard tools), novel (4 novel objects), mixed (2 + 2)
  seed               layout / house / which 4 tasks the distractors come from
No house items are kept on the surface (keep_items []): the 4 distractors are the clutter, and five candidates
plus kitchen items rarely fit on one counter.
Within a task and seed the same 4 distractor OBJECTS (tasks) and the same house are used for every target version and
distractor type, so conditions are compared on matched layouts; only the versions change.
Distractors never come from a task whose tool could also do the target task (OVERLAP).
Assets: embodied/assets/<name>/thor/<name>.json (thor/import_review.py); episodes whose assets are not imported yet are
listed with "missing" and should be skipped (or rebuilt once the meshes are in).

Usage (from nvrd/): python3 embodied/episodes/build_selection_episodes.py [--objects comb_hair,scoop_stir_soup]
                    [--seeds 3] [--out embodied/episodes/selection_v1.json]
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)  # embodied/
NVRD = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(NVRD, "affordance-test", "code", "image_generation"))
from generate_affordance_guided import SCENARIOS  # noqa: E402

OBJECTS = ["comb_hair", "cut_food", "dig_soil", "hammer_nail", "insert_screw", "peel_vegetable", "roll_dough",
           "scoop_stir_soup", "snip_stems", "squeeze_juice", "water_plant"]
# tools that could also do each other's task: never distractors for one another
OVERLAP = {"cut_food": {"peel_vegetable", "snip_stems"}, "peel_vegetable": {"cut_food"}, "snip_stems": {"cut_food"},
           "dig_soil": {"scoop_stir_soup"}, "scoop_stir_soup": {"dig_soil"}}
ADJ = os.path.join(os.path.dirname(NVRD), "prolific-novel-concepts", "perturbation-study", "adjudication_results.json")


def imported(name):
    return os.path.isfile(os.path.join(ROOT, "assets", name, "thor", f"{name}.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", default=",".join(OBJECTS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "selection_v1.json"))
    args = ap.parse_args()
    adj = json.load(open(ADJ))["sequences"]
    episodes = []
    for oid in args.objects.split(","):
        task = SCENARIOS[oid][0]
        targets = [("canonical", f"{oid}__canonical__0"), ("original", f"{oid}__original__0")]
        for pert in ("deform", "add", "remove"):
            k = (adj.get(f"{oid}/{pert}") or {}).get("final", 0)
            if k >= 1:
                targets.append((f"{pert}{k}", f"{oid}__{pert}__{k}"))
        pool = [o for o in OBJECTS if o != oid and o not in OVERLAP.get(oid, set())]
        for seed in range(1, args.seeds + 1):
            rng = random.Random(f"{oid}-{seed}")
            others = rng.sample(pool, 4)
            house = rng.randrange(0, 500)
            mixed_novel = set(rng.sample(others, 2))  # which two are novel in the mixed condition
            for tv, target in targets:
                for dt in ("canonical", "novel", "mixed"):
                    dis = [f"{o}__{'original' if dt == 'novel' or (dt == 'mixed' and o in mixed_novel) else 'canonical'}__0"
                           for o in others]
                    cands = [target] + dis
                    ep = {"id": f"{oid}__{tv}__{dt}__s{seed}", "task_id": oid,
                          "task": f"I need a tool for {task}. Find it, pick it up, and say done.",
                          "target_version": tv, "distractor_type": dt, "candidates": cands, "target": target,
                          "distractor_tasks": others, "house": house, "seed": seed,
                          "keep_items": [], "placement": {"inset_m": 0.08, "min_gap_m": 0.06},
                          "start_dist": [0.5, 1.0]}  # 2026-12-22: closer start (small tools were a few pixels wide)
                    missing = [c for c in cands if not imported(c)]
                    if missing:
                        ep["missing"] = missing
                    episodes.append(ep)
    json.dump(episodes, open(args.out, "w"), indent=1)
    ready = sum("missing" not in e for e in episodes)
    print(f"{len(episodes)} episodes -> {args.out}  ({ready} with every asset imported)")


if __name__ == "__main__":
    main()

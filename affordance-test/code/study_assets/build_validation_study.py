"""
Assets for the model-validation study (prolific-novel-concepts/affordance-validation/): people see one part of a
novel object plus one model's answer for it (its single best synthia functionality and one-sentence justification)
and rate it Agree / Neutral / Disagree with an explanation.

Models (see MODELS), read from
json/affordance_justification_<model>_synthia/ (vocabularies.synthia_filtered.label / .justification).

Groups: the 30 objects are split into N_SETS sets with balanced part counts; each set has ROTATIONS rotations in
which the i-th part of the set is paired with MODELS[(i + r) % len(MODELS)]. Within a group every part appears once
(no one rates a part twice) and the models are mixed. With ROTATIONS = 1 (current: 2 groups) each part is rated for
one model; ROTATIONS = len(MODELS) would rate every part for every model. Groups = N_SETS x ROTATIONS;
link ?GROUP=<0..groups-1>&ID=<name>.

Writes affordance-validation/validation_items.json.
Usage (from nvrd/affordance-test/): python3 code/study_assets/build_validation_study.py
"""
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # affordance-test
REPO = os.path.join(os.path.dirname(os.path.dirname(HERE)), "prolific-novel-concepts")
MANIFESTS = os.path.join(REPO, "affordance-study", "manifests")
OUT = os.path.join(REPO, "affordance-validation", "validation_items.json")
# 2026-11-25: 3 models and 2 groups (user's choice). Molmo2 was swapped for Gemini 3.8 Flash (a Batch B model):
# Molmo2's top answer was "none" on 98% of parts. Gemini was labelled the same way as the others (forced choice over
# the full synthia list + one-sentence justification; label_gpt_api.py --add-label, NO_SCHEMA=1, reasoning low).
MODELS = ["gemini-3.8-flash", "qwen3.5-4b", "gemma4-e4b"]
VOCAB = "synthia_filtered"
N_SETS = 2
ROTATIONS = 1  # one rotation per set -> 2 groups; each part is rated for one model (rotated across parts)


def main():
    objects = sorted(f[:-5] for f in os.listdir(MANIFESTS) if f.startswith("shape_"))
    parts = {o: json.load(open(os.path.join(MANIFESTS, f"{o}.json")))["regions"] for o in objects}
    answers = {}
    missing = []
    for m in MODELS:
        for o in objects:
            p = os.path.join(HERE, "json", f"affordance_justification_{m}_synthia", f"{o}_affordance_justification.json")
            for r in json.load(open(p))["regions"]:
                v = r["vocabularies"][VOCAB]
                if not v.get("label"):
                    missing.append((m, o, r["region_id"]))
                answers[(m, r["region_id"])] = (v.get("label"), (v.get("justification") or "").strip())
    if missing:
        raise SystemExit(f"{len(missing)} parts have no label yet, e.g. {missing[:3]} (run label_gpt_api.py --add-label)")

    # balanced object sets: largest objects first, snake order
    sets = [[] for _ in range(N_SETS)]
    loads = [0] * N_SETS
    for o in sorted(objects, key=lambda x: -len(parts[x])):
        i = min(range(N_SETS), key=lambda k: (loads[k], len(sets[k])))
        sets[i].append(o)
        loads[i] += len(parts[o])
    groups = []
    for s in sets:
        items = [(o, r) for o in sorted(s) for r in parts[o]]
        for rot in range(ROTATIONS):
            g = []
            for i, (o, r) in enumerate(items):
                m = MODELS[(i + rot) % len(MODELS)]
                label, just = answers[(m, r["region_id"])]
                g.append({"object": o, "part": r["part"], "region_id": r["region_id"], "n_parts": len(parts[o]),
                          "model": m, "label": label, "justification": just,
                          # the part's 10-option list from the original study, shown with the answer highlighted
                          "options": r.get("bank", []), "label_in_options": label in r.get("bank", [])})
            groups.append(g)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"models": MODELS, "vocabulary": VOCAB, "object_sets": sets, "groups": groups}, open(OUT, "w"), indent=2)
    print(f"{len(groups)} groups ({N_SETS} object sets x {ROTATIONS} model rotation(s)); "
          f"trials per group: {sorted({len(g) for g in groups})}; parts per set: {loads}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

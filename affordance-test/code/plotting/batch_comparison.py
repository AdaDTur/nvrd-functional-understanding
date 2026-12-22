"""
Two batches of models on the original 30-object study (synthia option banks):

  Batch A (built the banks): molmo2-4b, gemma4-e4b, qwen3.5-4b, gpt-5.4. Their top-10 lists produced the
           options people saw, so they are scored as RANKERS: Spearman between their scores for the 10 shown
           options and the people's pick shares (log-prob probabilities for the open models; rank points for
           GPT-5.4's generated list, its only mode).
  Batch B (tested like humans): models that played no part in the banks, run through the same task as a
           participant (json/model_participant_<model>.json, code/model_probing/model_as_participant.py).

Every comparison uses the same trials: each part with >= 2 people, each held-out person p; the reference is
the OTHER people's pick shares on that part (so p never counts against themselves). Reported per system:
  rho          Spearman of the system's picks/scores vs the others' shares, over the 10 shown options
  rho_matched  Batch B only: the model's first n picks, n = the number of options person p picked
  jaccard      mean Jaccard with each other person's picks (Batch B: matched picks)
Agreement WITHIN each group, per part: people (every pair of people), Batch A (every pair of models,
Spearman of scores), Batch B (every pair of models, Spearman and Jaccard of their picks).

Outputs: figures/human_vs_model/batches.png, json/batch_comparison.json
Usage (from nvrd/affordance-test/): ../venv_vlm/bin/python3 code/plotting/batch_comparison.py
"""
import collections
import glob
import itertools
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from compare_human_model import GRID, HERE, INK, INK2, PROBS, SURFACE, load_models, norm, spearman  # noqa: E402
from human_model_alignment import gen_points, load_people, shares  # noqa: E402

BATCH_A = [("molmo2-4b", "logprob"), ("gemma4-e4b", "logprob"), ("qwen3.5-4b", "logprob"), ("gpt-5.4", "generation")]
NAMES = {"molmo2-4b": "Molmo2-4B", "gemma4-e4b": "Gemma-4-E4B", "qwen3.5-4b": "Qwen3.5-4B", "gpt-5.4": "GPT-5.4"}
OUT_FIG = os.path.join(HERE, "figures", "human_vs_model", "batches.png")
OUT_JSON = os.path.join(HERE, "json", "batch_comparison.json")


def jac(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0


def main():
    parts, _, shown, _ = load_people()
    eval_parts = {k: v for k, v in parts.items() if len(v) >= 2}
    models = load_models(sorted({o for o, _ in parts}))

    def a_scores(m, mode, key):
        if mode == "logprob":
            return PROBS[m].get(key)
        r = models[m]["generation"].get(key)
        return gen_points(r) if r is not None else None

    batch_b = {}
    for f in sorted(glob.glob(os.path.join(HERE, "json", "model_participant_*.json"))):
        d = json.load(open(f))
        if "pick" in os.path.basename(f).split("_")[-1]:  # the one-pick Gemini variant is a separate condition
            continue
        batch_b[d["model"].split("/")[-1]] = {(a["object"], a["region_id"]): [norm(x) for x in a["selected"]]
                                             for a in d["parts"]}

    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for key, ppl in eval_parts.items():
        opts = shown[key]
        for p, picks in ppl.items():
            others = {q: s for q, s in ppl.items() if q != p}
            ref = shares(others, opts)
            n = max(1, len(picks & set(opts)) or len(picks))
            acc["A person"]["rho"].append(spearman([float(o in picks) for o in opts], ref))
            acc["A person"]["jaccard"].append(np.mean([jac(picks, s) for s in others.values()]))
            for m, mode in BATCH_A:
                sc = a_scores(m, mode, key)
                if sc:
                    acc[f"A: {NAMES[m]}"]["rho"].append(spearman([sc.get(o, 0) for o in opts], ref))
            for m, table in batch_b.items():
                sel = table.get(key)
                if sel is None:
                    continue
                full, matched = set(sel), set(sel[:n])
                acc[f"B: {m}"]["rho"].append(spearman([float(o in full) for o in opts], ref))
                acc[f"B: {m}"]["rho_matched"].append(spearman([float(o in matched) for o in opts], ref))
                acc[f"B: {m}"]["jaccard"].append(np.mean([jac(matched, s) for s in others.values()]))
                acc[f"B: {m}"]["picks"].append(len(full))
    per_system = {k: {m: float(np.nanmean(v)) for m, v in d.items()} for k, d in acc.items()}

    # agreement within each group
    within = collections.defaultdict(list)
    for key, ppl in eval_parts.items():
        opts = shown[key]
        for a, b in itertools.combinations(ppl.values(), 2):
            within["people: rho"].append(spearman([float(o in a) for o in opts], [float(o in b) for o in opts]))
            within["people: jaccard"].append(jac(a, b))
        for (m1, d1), (m2, d2) in itertools.combinations(BATCH_A, 2):
            s1, s2 = a_scores(m1, d1, key), a_scores(m2, d2, key)
            if s1 and s2:
                within["Batch A: rho"].append(spearman([s1.get(o, 0) for o in opts], [s2.get(o, 0) for o in opts]))
        for m1, m2 in itertools.combinations(batch_b, 2):
            x, y = batch_b[m1].get(key), batch_b[m2].get(key)
            if x is not None and y is not None:
                within["Batch B: rho"].append(spearman([float(o in x) for o in opts], [float(o in y) for o in opts]))
                within["Batch B: jaccard"].append(jac(set(x), set(y)))
    within = {k: float(np.nanmean(v)) for k, v in within.items()}

    json.dump({"per_system": per_system, "within_group": within, "n_parts": len(eval_parts),
               "batch_a": [f"{m} ({mode})" for m, mode in BATCH_A], "batch_b": sorted(batch_b)},
              open(OUT_JSON, "w"), indent=2)

    # figure: like-for-like rho per system, grouped
    order = ["A person"] + [f"A: {NAMES[m]}" for m, _ in BATCH_A] + sorted(k for k in per_system if k.startswith("B: "))
    vals = [per_system[k].get("rho_matched", per_system[k]["rho"]) for k in order]
    cols = [INK2] + ["#2a78d6"] * len(BATCH_A) + ["#eb6834"] * (len(order) - 1 - len(BATCH_A))
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(order))
    ax.bar(x, vals, color=cols, edgecolor=SURFACE, linewidth=2, width=0.72)
    for xi, v in zip(x, vals):
        ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.axhline(per_system["A person"]["rho"], color=INK, ls="--", lw=1.2)
    ax.set_xticks(x)
    # (adv) = advantaged: chose from the same 10-option bank people saw, instead of the full vocabulary
    # (user, 2026-11-30); that is every Batch B model (model_as_participant.py)
    ax.set_xticklabels([k.replace("A: ", "").replace("B: ", "") + (" (adv)" if k.startswith("B: ") else "")
                        for k in order], rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Spearman ρ with the other people's pick shares")
    ax.grid(axis="y", color=GRID, lw=0.8)
    from matplotlib.patches import Patch
    ax.legend([Patch(facecolor=INK2), Patch(facecolor="#2a78d6"), Patch(facecolor="#eb6834")],
              ["a held-out person", "Batch A: built the banks (scores)", "Batch B: tested like a person (matched picks)"],
              frameon=False, loc="upper left", fontsize=9)
    ax.set_title(f"Who matches the group? Same trials and reference for everyone ({len(eval_parts)} parts)",
                 loc="left", color=INK)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    fig.tight_layout()
    fig.text(0.01, 0.005, "(adv) = advantaged: chose from the same 10-option bank people saw, instead of the full "
             "vocabulary.", fontsize=8.5, color=INK2)
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"{len(eval_parts)} parts with >= 2 people")
    print(f"{'system':34s} {'rho':>6} {'rho_matched':>12} {'jaccard':>8} {'picks':>6}")
    for k in order:
        d = per_system[k]
        print(f"{k:34s} {d['rho']:6.2f} {d.get('rho_matched', float('nan')):12.2f} "
              f"{d.get('jaccard', float('nan')):8.2f} {d.get('picks', float('nan')):6.2f}")
    print("\nagreement within each group:")
    for k, v in within.items():
        print(f"  {k:20s} {v:.2f}")
    print(f"figure -> {OUT_FIG}\nnumbers -> {OUT_JSON}")


if __name__ == "__main__":
    main()

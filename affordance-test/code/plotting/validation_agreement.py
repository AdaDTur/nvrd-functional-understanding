"""
Model-validation study (prolific-novel-concepts/affordance-validation): how often people agree with each model's
affordance answer for a part.

  Bars     share of Agree / Neutral / Disagree ratings per model, pooled over raters (100% stacked bars)
           (a per-rater panel was dropped, user 2026-11-30: the pooled bars already show it)
  Footer   inter-rater reliability: Krippendorff's alpha (interval, Agree=1/Neutral=0/Disagree=-1) over all
           items, Fleiss' kappa per group (raters see one of two item groups; items rated by all of that group's raters)

Input:   json/validation_responses_long.json (one row per rating: p, g, item, model, label, rating), exported from
         the "validation" tab of the response sheet
Outputs: figures/human_vs_model/validation_agreement.png / .pdf
Usage (from nvrd/affordance-test/): ../venv_vlm/bin/python3 code/plotting/validation_agreement.py
"""
import collections
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
SRC = os.path.join(HERE, "json", "validation_responses_long.json")
OUT = os.path.join(HERE, "figures", "human_vs_model", "validation_agreement")

NAMES = {"gemini-3.8-flash": "Gemini", "qwen3.5-4b": "Qwen", "gemma4-e4b": "Gemma"}
SCORE = {"Agree": 1, "Neutral": 0, "Disagree": -1}
# reference palette: diverging blue <-> red, gray midpoint; chrome inks
COL = {"Agree": "#257de0", "Neutral": "#c2c2c2", "Disagree": "#ec4647"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def krippendorff_interval(units):
    units = [u for u in units if len(u) >= 2]
    n = sum(len(u) for u in units)
    do = sum((a - b) ** 2 / (len(u) - 1) for u in units for a, b in itertools.permutations(u, 2)) / n
    vals = [v for u in units for v in u]
    de = sum((a - b) ** 2 for a, b in itertools.permutations(vals, 2)) / (n * (n - 1))
    return 1 - do / de


def fleiss(mat):
    mat = np.asarray(mat, float)
    n = mat.sum(1)[0]
    p_i = (mat * (mat - 1)).sum(1) / (n * (n - 1))
    p_j = mat.sum(0) / mat.sum()
    return (p_i.mean() - (p_j ** 2).sum()) / (1 - (p_j ** 2).sum())


def main():
    rows = json.load(open(SRC))
    raters = sorted({r["p"] for r in rows})
    models = sorted({r["model"] for r in rows},
                    key=lambda m: -np.mean([r["rating"] == "Agree" for r in rows if r["model"] == m]))

    # reliability
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["p"]][(r["g"], r["item"])] = r["rating"]
    keys = {k for p in raters for k in by[p]}
    alpha = krippendorff_interval([[SCORE[by[p][k]] for p in raters if k in by[p]] for k in keys])
    group_kappa = {}
    for g in sorted({k[0] for k in keys}):
        rs = [p for p in raters if any(k[0] == g for k in by[p])]
        ks = [k for k in keys if k[0] == g and all(k in by[p] for p in rs)]
        if len(rs) >= 2 and ks:
            group_kappa[g] = (fleiss([[sum(by[p][k] == c for p in rs) for c in SCORE] for k in ks]), len(rs), len(ks))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax1 = plt.subplots(figsize=(6.6, 3.6))
    y = np.arange(len(models))[::-1]

    # 100% stacked bars with a 2px surface gap between segments
    for yi, m in zip(y, models):
        rs = [r["rating"] for r in rows if r["model"] == m]
        left = 0
        for c in SCORE:
            share = rs.count(c) / len(rs) * 100
            ax1.barh(yi, share, left=left, height=0.56, color=COL[c], edgecolor="white", linewidth=2)
            if share >= 7:
                ax1.text(left + share / 2, yi, f"{share:.0f}%", ha="center", va="center", fontsize=9,
                         color="white" if c != "Neutral" else INK)
            left += share
    ax1.set_yticks(y, [f"{NAMES.get(m, m)}\nn = {sum(r['model'] == m for r in rows)} ratings" for m in models],
                   color=INK)
    ax1.tick_params(axis="y", length=0)
    ax1.set_xlim(0, 100)
    ax1.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax1.set_xlabel("Share of ratings (all human annotators pooled)")
    ax1.set_title("How human annotators rated each model's answer", loc="left", color=INK, fontsize=11)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[c]) for c in SCORE]
    ax1.legend(handles, list(SCORE), ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2),
               fontsize=9, labelcolor=INK2, handlelength=1.2)

    for ax in (ax1,):
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    gk = "; ".join(f"group {g.split('-')[-1]} {k:.2f} ({n} human annotators)" for g, (k, n, _) in group_kappa.items())
    fig.text(0.01, -0.25, f"{len(rows)} ratings of {len(keys)} model answers by {len(raters)} human annotators.\n"
             f"Inter-annotator reliability: Krippendorff's α = {alpha:.2f} (all items);\n"
             f"Fleiss' κ: {gk}.",
             fontsize=8.5, color=INK2)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    print(f"-> {OUT}.png/.pdf  alpha={alpha:.2f} fleiss={group_kappa}")


if __name__ == "__main__":
    main()

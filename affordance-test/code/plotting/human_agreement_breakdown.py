"""
Why people agree so little with each other in the original 30-object study (part questions).

  A  mean pairwise Jaccard between two people's picks on the same part: as collected, without pairs where
     someone said "none", with labels collapsed into the function groups (json/synthia_function_groups.json),
     and both; against chance (random picks of the same size from the 10 options shown)
  B  label consensus: when someone picks a label, the share of the OTHER people on that part who also pick it
     (labels picked >= 15 times)
  C  the most common clashes: pairs of people on the same part where one picked X and the other Y

Input:   responses_long.csv, json/synthia_function_groups.json
Outputs: figures/human_vs_model/human_agreement_breakdown.png / .pdf
Usage (from nvrd/affordance-test/): ../venv_vlm/bin/python3 code/plotting/human_agreement_breakdown.py
"""
import collections
import csv
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
OUT = os.path.join(HERE, "figures", "human_vs_model", "human_agreement_breakdown")
MIN_PICKS, N_CLASH = 15, 12
BLUE, GREY, INK, INK2, GRID, AXIS = "#257de0", "#c2c2c2", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def norm(x: str) -> str:
    return x.strip().lower()


def jac(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def load():
    parts, opts = collections.defaultdict(dict), {}
    with open(os.path.join(HERE, "responses_long.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["question"] != "part":
                continue
            k = (r["object"], r["region_id"])
            parts[k][r["participant"]] = {norm(x) for x in r["selected"].split("|") if x.strip()}
            opts[k] = [norm(x) for x in r["options_shown"].split("|") if x.strip()]
    return {k: v for k, v in parts.items() if len(v) >= 2}, opts


def group_map() -> dict:
    g = json.load(open(os.path.join(HERE, "json", "synthia_function_groups.json")))
    groups, out = g.get("groups", g), {}
    if isinstance(groups, dict):
        for name, labs in groups.items():
            for l in (labs if isinstance(labs, list) else labs.get("labels", [])):
                out[norm(l)] = name
    else:
        for grp in groups:
            for l in grp.get("labels", grp.get("members", [])):
                out[norm(l)] = grp.get("name")
    return out


def main():
    parts, opts = load()
    gm = group_map()
    grp = lambda s: {gm.get(x, x) for x in s}  # noqa: E731
    pairs = [(k, v[a], v[b]) for k, v in parts.items() for a, b in itertools.combinations(sorted(v), 2)]
    no_none = [p for p in pairs if "none" not in p[1] and "none" not in p[2]]
    rng = np.random.default_rng(0)
    chance = []
    for k, a, b in pairs:
        o = opts[k]
        if len(o) >= max(len(a), len(b)):
            chance.append(np.mean([jac(set(rng.choice(o, len(a), replace=False)), set(rng.choice(o, len(b), replace=False)))
                                   for _ in range(50)]))
    ladder = [("As\ncollected", np.mean([jac(a, b) for _, a, b in pairs])),
              ("Without\n\"none\" pairs", np.mean([jac(a, b) for _, a, b in no_none])),
              ("Labels grouped\n(23 groups)", np.mean([jac(grp(a), grp(b)) for _, a, b in pairs])),
              ("Grouped, without\n\"none\" pairs", np.mean([jac(grp(a), grp(b)) for _, a, b in no_none]))]
    ch = float(np.mean(chance))

    cons, n = collections.defaultdict(list), collections.Counter()
    for v in parts.values():
        for p, s in v.items():
            others = [v[q] for q in v if q != p]
            for l in s:
                cons[l].append(np.mean([l in o for o in others]))
                n[l] += 1
    labels = sorted([l for l in cons if n[l] >= MIN_PICKS], key=lambda l: -np.mean(cons[l]))

    clash = collections.Counter()
    for _, a, b in pairs:
        for x in a - b:
            for y in b - a:
                clash[tuple(sorted((x, y), key=lambda t: (t != "none", t)))] += 1
    top = clash.most_common(N_CLASH)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                         "xtick.color": INK2, "ytick.color": INK, "axes.labelcolor": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.1], "wspace": 0.55})

    ax = axes[0]
    y = np.arange(len(ladder))[::-1]
    ax.barh(y, [v for _, v in ladder], height=0.56, color=BLUE)
    for yi, (_, v) in zip(y, ladder):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=9.5, color=INK)
    ax.axvline(ch, color=INK2, ls=(0, (3, 3)), lw=1.2)
    ax.text(ch + 0.008, -0.62, f"chance {ch:.2f}", fontsize=8.5, color=INK2)
    ax.set_ylim(-0.8, len(ladder) - 0.5)
    ax.set_yticks(y, [l for l, _ in ladder])
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("Mean Jaccard, two human annotators\non the same part")
    ax.set_title("A  How much agreement is recoverable", loc="left", color=INK, fontsize=11)

    ax = axes[1]
    y = np.arange(len(labels))[::-1]
    vals = [np.mean(cons[l]) * 100 for l in labels]
    ax.barh(y, vals, height=0.62, color=[GREY if l == "none" else BLUE for l in labels])
    for yi, l, v in zip(y, labels, vals):
        ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [f"{l}  (n={n[l]})" for l in labels], fontsize=9)
    ax.set_xlim(0, 65)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_xlabel("Share of other human annotators on the\npart who also pick it")
    ax.set_title("B  Which labels human annotators converge on", loc="left", color=INK, fontsize=11)

    ax = axes[2]
    y = np.arange(len(top))[::-1]
    ax.barh(y, [c for _, c in top], height=0.62, color=[GREY if "none" in pr else BLUE for pr, _ in top])
    for yi, (_, c) in zip(y, top):
        ax.text(c + 1.5, yi, str(c), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [f"{a}  vs  {b}" for (a, b), _ in top], fontsize=9)
    ax.set_xlabel("Human annotator pairs, same part")
    ax.set_title("C  Most common points of contention", loc="left", color=INK, fontsize=11)
    ax.set_xlim(0, max(c for _, c in top) * 1.12)

    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    print(f"-> {OUT}.png/.pdf", [(l, round(v, 3)) for l, v in ladder], "chance", round(ch, 3))


if __name__ == "__main__":
    main()

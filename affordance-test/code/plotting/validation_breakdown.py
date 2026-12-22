"""
Where people disagreed with the models in the model-validation study (prolific-novel-concepts/affordance-validation).

  A  % Agree by the model's answer (labels with >= MIN_N ratings, all three models pooled), "none" in grey
  B  % Agree per model when its answer was "none" vs a real functionality
  C  what raters said instead, from the optional explanations on Disagree ratings: keyword themes, split by whether
     the model had answered "none" or a real label (one explanation can hit several themes)

Input:   json/validation_responses_long.json (one row per rating, with the rater's optional explanation)
Outputs: figures/human_vs_model/validation_breakdown.png / .pdf
Usage (from nvrd/affordance-test/): ../venv_vlm/bin/python3 code/plotting/validation_breakdown.py
"""
import collections
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
SRC = os.path.join(HERE, "json", "validation_responses_long.json")
OUT = os.path.join(HERE, "figures", "human_vs_model", "validation_breakdown")
MIN_N = 10
NAMES = {"gemini-3.8-flash": "Gemini", "qwen3.5-4b": "Qwen", "gemma4-e4b": "Gemma"}
SHORT = {"gemini-3.8-flash": "Gemini", "qwen3.5-4b": "Qwen", "gemma4-e4b": "Gemma"}
THEMES = {"support / stand\n(legs, load-bearing parts)": r"support|stand|leg|load|weight|balance",
          "hold / carry / display\n(hooks, protrusions)": r"\bhold|carry|hook|display|dangle|hang",
          "contain / cover": r"contain|cover|funnel",
          "penetrate / cut\n(sharp tips)": r"penetrat|sharp|cut|pierc",
          "the part has\nno function": r"no function|not .*function|doesn.t .*function|any functionality"}
BLUE, GREY, INK, INK2, GRID, AXIS = "#257de0", "#a8a8a8", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def agree(xs):
    return float(np.mean([x["rating"] == "Agree" for x in xs])) * 100 if xs else float("nan")


def main():
    rows = json.load(open(SRC))
    for r in rows:
        r["label"] = str(r["label"]).lower()
    models = [m for m in NAMES if any(r["model"] == m for r in rows)]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                         "xtick.color": INK2, "ytick.color": INK, "axes.labelcolor": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 0.9, 1], "wspace": 0.85})

    # A: by answer label
    ax = axes[0]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    labels = sorted([l for l in by if len(by[l]) >= MIN_N], key=lambda l: agree(by[l]))[::-1]
    y = np.arange(len(labels))[::-1]
    vals = [agree(by[l]) for l in labels]
    ax.barh(y, vals, height=0.62, color=[GREY if l == "none" else BLUE for l in labels])
    for yi, l, v in zip(y, labels, vals):
        ax.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [l.replace('_', ' ') for l in labels], fontsize=8.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% Agree with the model's answer")
    ax.set_title("A  Agreement by the model's answer", loc="left", color=INK, fontsize=11)

    # B: none vs real label, per model
    ax = axes[1]
    y = np.arange(len(models))[::-1]
    h = 0.36
    for yi, m in zip(y, models):
        xs = [r for r in rows if r["model"] == m]
        for off, sel, col in ((h / 2, [r for r in xs if r["label"] != "none"], BLUE),
                              (-h / 2, [r for r in xs if r["label"] == "none"], GREY)):
            v = agree(sel)
            ax.barh(yi + off, v, height=h, color=col, edgecolor="white", linewidth=2)
            ax.text(v + 1.5, yi + off, f"{v:.0f}%  (n={len(sel)})", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [NAMES[m] for m in models])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% Agree")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GREY)],
              ["answer was a functionality", "answer was \"none\""], frameon=False, fontsize=8.5, labelcolor=INK2,
              loc="upper left", bbox_to_anchor=(0, -0.13), ncol=1)
    ax.set_title("B  \"None\" vs a functionality", loc="left", color=INK, fontsize=11)

    # C: themes in Disagree explanations
    ax = axes[2]
    ex = [r for r in rows if r["rating"] == "Disagree" and r.get("explanation")]
    counts = {k: collections.Counter() for k in THEMES}
    for r in ex:
        for k, p in THEMES.items():
            if re.search(p, r["explanation"].lower()):
                counts[k]["none" if r["label"] == "none" else "label"] += 1
    keys = sorted(THEMES, key=lambda k: -sum(counts[k].values()))
    y = np.arange(len(keys))[::-1]
    a = [counts[k]["none"] for k in keys]
    b = [counts[k]["label"] for k in keys]
    ax.barh(y, a, height=0.6, color=GREY, edgecolor="white", linewidth=2)
    ax.barh(y, b, left=a, height=0.6, color=BLUE, edgecolor="white", linewidth=2)
    for yi, i, j in zip(y, a, b):
        ax.text(i + j + 1, yi, str(i + j), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, keys, fontsize=9)
    ax.set_xlim(0, max(i + j for i, j in zip(a, b)) * 1.15)
    ax.set_xlabel(f"Disagree explanations (of {len(ex)})")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
              ["model had said \"none\"", "model gave a functionality"], frameon=False, fontsize=8.5,
              labelcolor=INK2, loc="lower right")
    ax.set_title("C  What human annotators said it should be", loc="left", color=INK, fontsize=11)

    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    print(f"-> {OUT}.png/.pdf")


if __name__ == "__main__":
    main()

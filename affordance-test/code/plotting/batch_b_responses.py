"""
What the Batch B models (tested like a participant, json/model_participant_<model>.json) answer on average on the
original 30-object study's part questions.

For each model we take the share of its picks that went to each functionality, then average over the models, so
every model counts equally however many options it ticked. Shown: the 15 functionalities Batch B picks most;
bar = Batch B average, dots = the individual models (spread).

Inputs:  json/model_participant_<model>.json (Batch B; *_pick1 variants are skipped)
Outputs: figures/human_vs_model/batch_b_responses.png / .pdf
Usage (from nvrd/affordance-test/): ../venv_vlm/bin/python3 code/plotting/batch_b_responses.py
"""
import collections
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
OUT = os.path.join(HERE, "figures", "human_vs_model", "batch_b_responses")
TOP = 15
BLUE, INK, INK2, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def norm(x: str) -> str:
    return x.strip().lower()


def shares(pick_lists) -> collections.Counter:
    """Share of one responder's picks per functionality."""
    c = collections.Counter(norm(p) for picks in pick_lists for p in picks if p.strip())
    n = sum(c.values()) or 1
    return collections.Counter({k: v / n for k, v in c.items()})


def main():
    models = {}
    for f in sorted(glob.glob(os.path.join(HERE, "json", "model_participant_*.json"))):
        if f.endswith("_pick1.json"):
            continue
        d = json.load(open(f))
        name = os.path.basename(f)[len("model_participant_"):-len(".json")]
        models[name] = shares([p["selected"] for p in d["parts"]])
    def avg(group):
        keys = {k for s in group.values() for k in s}
        return {k: np.mean([s.get(k, 0) for s in group.values()]) for k in keys}
    b = avg(models)
    labels = sorted(b, key=lambda k: -b[k])[:TOP]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                         "xtick.color": INK2, "ytick.color": INK, "axes.labelcolor": INK2})
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, [b[k] * 100 for k in labels], height=0.56, color=BLUE, edgecolor="white", linewidth=2,
            label=f"average of the {len(models)} models")
    for yi, k in zip(y, labels):
        ax.plot([models[m].get(k, 0) * 100 for m in models], [yi] * len(models), "o", ms=5, mfc="white",
                mec=INK, mew=1, zorder=3)
    ax.plot([], [], "o", ms=4.5, mfc="white", mec=INK, mew=1, label="individual models")
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    ax.set_xlabel("Share of a model's selections across all parts")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=INK2)
    ax.set_title(f"Participant models: the {TOP} functionalities they select most", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    print(f"-> {OUT}.png/.pdf")
    for k in labels:
        print(f"  {k:12s} B={b[k]:.3f} models=" +
              " ".join(f"{models[m].get(k, 0):.2f}" for m in models))


if __name__ == "__main__":
    main()

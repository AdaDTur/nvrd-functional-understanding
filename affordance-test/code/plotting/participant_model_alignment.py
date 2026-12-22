"""
Human-model agreement for the six participant models (Batch B) only, for the manuscript.

  Bars     per model, Spearman rho of its 0/1 picks vs the OTHER people's pick shares on a part (averaged over
           parts x held-out people): all of its picks (gray) and its first n picks, n = the held-out person's
           pick count (blue, "matched")
  Lines    a held-out person vs the other people (dashed, the human baseline) and the Spearman-Brown corrected
           split-half reliability of the group (dotted, the ceiling)

Input:   json/batch_comparison.json (code/plotting/batch_comparison.py), json/human_model_alignment.json
Outputs: figures/human_vs_model/participant_model_alignment.png / .pdf
Usage (from nvrd/affordance-test/): ../venv_vlm/bin/python3 code/plotting/participant_model_alignment.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
OUT = os.path.join(HERE, "figures", "human_vs_model", "participant_model_alignment")
NAMES = {"claude-sonnet-5.5": "Claude", "gemini-3.8-flash": "Gemini", "glm-5v-turbo": "GLM",
         "grok-4.7": "Grok", "llama-4-maverick": "Llama", "mistral-medium-3-5": "Mistral"}
BLUE, GRAY = "#257de0", "#c2c2c2"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def main():
    bc = json.load(open(os.path.join(HERE, "json", "batch_comparison.json")))["per_system"]
    al = json.load(open(os.path.join(HERE, "json", "human_model_alignment.json")))
    person = bc["A person"]["rho"]
    ceiling = al["part"]["humans split-half"]["rho_spearman_brown"]
    rows = sorted([(NAMES[k[3:]], v["rho"], v["rho_matched"]) for k, v in bc.items() if k.startswith("B: ")],
                  key=lambda r: r[1])

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    y = np.arange(len(rows))
    h = 0.36
    ax.barh(y + h / 2 + 0.01, [r[1] for r in rows], h, color=GRAY, label="all picks")
    ax.barh(y - h / 2 - 0.01, [r[2] for r in rows], h, color=BLUE, label="matched picks")
    for i, (_, full, matched) in enumerate(rows):
        ax.text(full + 0.006, i + h / 2, f"{full:.2f}", va="center", fontsize=6.5, color=INK2)
        ax.text(matched + 0.006, i - h / 2, f"{matched:.2f}", va="center", fontsize=6.5, color=INK)
    ax.axvline(person, color=INK, ls="--", lw=1)
    ax.axvline(ceiling, color=INK, ls=":", lw=1.2)
    ax.text(person - 0.008, len(rows) - 0.35, f"human annotator {person:.2f}", fontsize=6.5, color=INK, va="bottom", ha="right")
    ax.text(ceiling - 0.008, len(rows) - 0.35, f"split-half {ceiling:.2f}", fontsize=6.5, color=INK, va="bottom", ha="right")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.set_xlim(0, 0.6)
    ax.set_ylim(-0.7, len(rows) + 0.1)
    ax.set_xlabel(r"Spearman $\rho$ vs. other human annotators", color=INK2)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, frameon=False, fontsize=7, handlelength=1.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    print(f"-> {OUT}.png/.pdf person={person:.3f} ceiling={ceiling:.3f}", rows)


if __name__ == "__main__":
    main()

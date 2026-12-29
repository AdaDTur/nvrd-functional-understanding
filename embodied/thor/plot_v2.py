"""
One-figure summary of the v2 static tool-selection runs (episodes/build_selection_v2.py), 2026-12-29.

Every model with runs/<model>/selection_v2__static/results.json is included. Replies are re-scored with
static_select.parse_choice, as in analyze_v2.py. Each bar is 100% of a condition's episodes, split by what the model
chose: the target (the version made for the task), the canonical tool, a distractor, or "none".
Panels: (a) overall and canonical present / absent, (b) target version, (c) number and type of distractors,
(d) forced inspection x number of distractors; (b)-(d) use canonical-absent episodes with a novel target.
Usage (from nvrd/): venv_vlm/bin/python embodied/thor/plot_v2.py [out.png]
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, "static_select.py")).read()
exec(src[src.index("def parse_choice"):src.index("def sheet")])  # parse_choice without importing THOR

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs", "selection_v2_summary.png")
OUTS = ["target", "canonical", "distractor", "none"]
COLOURS = {"target": "#257de0", "canonical": "#f47230", "distractor": "#00b894", "none": "#f2a600"}
LABELS = {"target": "Target (novel version)", "canonical": "Canonical tool", "distractor": "Distractor",
          "none": "None acceptable"}
NAMES = {"anthropic_claude-haiku-5.5": "Claude Haiku 5.5", "openai_gpt-5.6-terra": "GPT-5.6 Terra",
         "qwen_qwen4-35b-a3b": "Qwen4-35B-A3B", "openai_gpt-5.6-luna": "GPT-5.6 Luna"}
VERSIONS = [("original", "Novel original"), ("remove2", "Part removal 2"), ("remove3", "Part removal 3"),
            ("deform2", "Shape deform 2"), ("deform4", "Shape deform 4"), ("deform5", "Shape deform 5")]

eps = {e["id"]: e for e in json.load(open(os.path.join(ROOT, "episodes", "selection_v2.json")))}


def load(path):
    rows = []
    for r in json.load(open(path)):
        if "error" in r:
            continue
        ep = eps[r["episode"]]
        c = parse_choice(r.get("raw") or "")
        asset = r["letters"].get(c) if c and c != "NONE" else None
        out = ("unparsed" if c is None else "none" if c == "NONE" else "target" if asset == ep["target"]
               else "canonical" if asset == ep["canonical"] else "distractor")
        rows.append({**ep, "out": out})
    return rows


models = []
for p in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "selection_v2__static", "results.json"))):
    d = p.split(os.sep)[-3]
    rows = load(p)
    if len(rows) < len(eps):
        print(f"{d}: {len(rows)}/{len(eps)} episodes so far (plotted as is)")
    models.append((NAMES.get(d, d), rows))

absent = lambda r: r["target_version"] != "canonical" and not r["canonical_present"]  # noqa: E731
PANELS = [
    ("(a) Overall", [("All episodes", lambda r: True),
                     ("Canonical present", lambda r: r["target_version"] != "canonical" and r["canonical_present"]),
                     ("Canonical absent", absent)]),
    ("(b) Target version (canonical absent)", [(n, lambda r, v=v: absent(r) and r["target_version"] == v)
                                               for v, n in VERSIONS]),
    ("(c) Distractors (canonical absent)", [("0", lambda r: absent(r) and r["n_distractors"] == 0)] +
     [(f"{n} {t}", lambda r, n=n, t=t: absent(r) and r["n_distractors"] == n and r["distractor_type"] == t)
      for n in (2, 4) for t in ("familiar", "mixed", "novel")]),
    ("(d) Forced inspection (canonical absent)",
     [(f"{n} distractors, {'inspect' if i else 'no inspect'}",
       lambda r, n=n, i=i: absent(r) and r["n_distractors"] == n and bool(r["inspect"]) == i)
      for n in (0, 2, 4) for i in (False, True)]),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#191919"})
nm = len(models)
heights = [len(c) * nm + 0.6 * len(c) for _, c in PANELS]
fig, axes = plt.subplots(2, 2, figsize=(13, 2.2 + 0.16 * max(heights) * 2),
                         gridspec_kw={"height_ratios": [max(heights[0], heights[1]), max(heights[2], heights[3])]})
for ax, (title, conds) in zip(axes.flat, PANELS):
    y, ticks, labels = 0, [], []
    for name, f in conds:
        for mi, (mname, rows) in enumerate(models):
            v = [r["out"] for r in rows if f(r)]
            left = 0
            for o in OUTS:
                w = 100 * v.count(o) / len(v) if v else 0
                if w:
                    ax.barh(y, w, left=left, height=0.8, color=COLOURS[o], edgecolor="white", linewidth=1.5)
                    if w >= 10:
                        ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=7.5,
                                color="white" if o in ("target", "distractor") else "#191919")
                left += w
            ax.text(101, y, f"n={len(v)}", va="center", fontsize=7, color="#666666")
            ticks.append(y)
            labels.append(name if nm == 1 else f"{name}  ·  {mname}" if mi == 0 else mname)
            y += 1
        y += 0.6
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of episodes")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[o]) for o in OUTS]
fig.legend(handles, [LABELS[o] for o in OUTS], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Static tool selection in AI2-THOR (v2, seed 1): what each model chose", y=1.035, fontsize=11)
fig.tight_layout(rect=(0, 0, 0.97, 0.97))
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"wrote {OUT}")

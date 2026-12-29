"""
Summary figures for the v2 static tool-selection runs (episodes/build_selection_v2.py), 2026-12-29: one figure per
factor, written to plots/selection_v2_{canonical,distractors,inspection}.png.

Every model with runs/<model>/selection_v2__static/results.json is included. Replies are re-scored with
static_select.parse_choice, as in analyze_v2.py. Each bar is 100% of a condition's episodes, split by what the model
chose: the target (the version made for the task), the canonical tool, a distractor, or "none".
Except where a panel says otherwise, episodes whose target is the canonical tool are left out (the model always gets
those right), and the distractor and inspection figures use canonical-absent episodes only.
Usage (from nvrd/): venv_vlm/bin/python embodied/thor/plot_v2.py [out dir]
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

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "plots")
OUTS = ["target", "canonical", "distractor", "none"]
COLOURS = {"target": "#257de0", "canonical": "#f47230", "distractor": "#00b894", "none": "#f2a600"}
LABELS = {"target": "Target (novel version)", "canonical": "Canonical tool", "distractor": "Distractor",
          "none": "None acceptable"}
NAMES = {"anthropic_claude-haiku-5.5": "Claude Haiku 5.5", "openai_gpt-5.6-terra": "GPT-5.6 Terra",
         "qwen_qwen4-35b-a3b": "Qwen4-35B-A3B", "openai_gpt-5.6-luna": "GPT-5.6 Luna"}
# 2026-12-29 (user): break down by edit type only, not by level (each level holds different objects)
EDITS = [("original", "Novel original"), ("add", "Part addition"), ("remove", "Part removal"),
         ("deform", "Shape deformation")]
edit = lambda r: r["target_version"].rstrip("0123456789")  # noqa: E731  remove3 -> remove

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
        print(f"{d}: {len(rows)}/{len(eps)} episodes so far, left out until its run is complete")
        continue
    models.append((NAMES.get(d, d), rows))

novel = lambda r: r["target_version"] != "canonical"  # noqa: E731
absent = lambda r: novel(r) and not r["canonical_present"]  # noqa: E731
present = lambda r: novel(r) and r["canonical_present"]  # noqa: E731
INSP = [("no inspection", False), ("forced inspection", True)]
TYPES = ("familiar", "mixed", "novel")
GAP = None  # space between groups of rows

FIGURES = {
    "canonical": ("Canonical tool present vs absent", [
        ("(a) All novel targets", [("Canonical present", present), ("Canonical absent", absent)]),
        ("(b) By edit type", sum([[(f"{n}, present", lambda r, v=v: present(r) and edit(r) == v),
                                        (f"{n}, absent", lambda r, v=v: absent(r) and edit(r) == v), GAP]
                                       for v, n in EDITS if any(edit(e) == v for e in eps.values())], [])[:-1]),
    ]),
    "distractors": ("Number and type of distractors (canonical absent)", [
        ("(a) Number", [(f"{n} distractors", lambda r, n=n: absent(r) and r["n_distractors"] == n) for n in (0, 2, 4)]),
        ("(b) Type (2 or 4 distractors)", [(t, lambda r, t=t: absent(r) and r["distractor_type"] == t) for t in TYPES]),
        ("(c) Number x type", [("0", lambda r: absent(r) and r["n_distractors"] == 0), GAP] + sum(
            [[(f"{n} {t}", lambda r, n=n, t=t: absent(r) and r["n_distractors"] == n and r["distractor_type"] == t)
              for t in TYPES] + [GAP] for n in (2, 4)], [])[:-1]),
    ]),
    "inspection": ("Forced inspection vs no inspection", [
        ("(a) Overall", sum([[(f"{g}, {i}", lambda r, f=f, b=b: f(r) and bool(r["inspect"]) == b) for i, b in INSP]
                             + [GAP] for g, f in (("Canonical present", present), ("Canonical absent", absent))],
                            [])[:-1]),
        ("(b) By number of distractors (canonical absent)", sum(
            [[(f"{n} distractors, {i}", lambda r, n=n, b=b: absent(r) and r["n_distractors"] == n
               and bool(r["inspect"]) == b) for i, b in INSP] + [GAP] for n in (0, 2, 4)], [])[:-1]),
        ("(c) By edit type (canonical absent)", sum(
            [[(f"{nm_}, {i}", lambda r, v=v, b=b: absent(r) and edit(r) == v and bool(r["inspect"]) == b)
              for i, b in INSP] + [GAP] for v, nm_ in EDITS if any(edit(e) == v for e in eps.values())], [])[:-1]),
    ]),
}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#191919"})
nm = len(models)
for key, (suptitle, panels) in FIGURES.items():
    size = lambda rows: sum(nm + 0.25 * (nm > 1) if r else 0.7 for r in rows)  # noqa: E731
    sizes = [size(rows) for _, rows in panels]
    figh = 0.9 * len(panels) + 0.27 * sum(sizes) + 0.6
    fig, axes = plt.subplots(len(panels), 1, figsize=(8.5, figh), squeeze=False,
                             gridspec_kw={"height_ratios": sizes})
    used = set()
    for ax, (title, conds), H in zip(axes[:, 0], panels, sizes):
        y, ticks, labels = 0, [], []
        for cond in conds:
            if cond is GAP:
                y += 0.7
                continue
            name, f = cond
            for mi, (mname, rows) in enumerate(models):
                v = [r["out"] for r in rows if f(r)]
                left = 0
                for o in OUTS:
                    w = 100 * v.count(o) / len(v) if v else 0
                    if w:
                        used.add(o)
                        ax.barh(y, w, left=left, height=0.8, color=COLOURS[o], edgecolor="white", linewidth=1.5)
                        if w >= 10:
                            ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=7.5,
                                    color="white" if o in ("target", "distractor") else "#191919")
                    left += w
                ax.text(101, y, f"n={len(v)}", va="center", fontsize=7, color="#666666")
                ticks.append(y)
                labels.append(name if nm == 1 else f"{name}  ·  {mname}" if mi == 0 else mname)
                y += 1
            y += 0.25 * (nm > 1)
        ax.set_ylim(H - 0.5, -0.5)  # same bar thickness in every panel
        ax.set_yticks(ticks, labels)
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of episodes")
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    shown = [o for o in OUTS if o in used]
    fig.tight_layout(h_pad=1.5)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=COLOURS[o]) for o in shown], [LABELS[o] for o in shown],
               loc="lower center", ncol=len(shown), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{suptitle}: what {'the model' if nm == 1 else 'each model'} chose\n(static selection in AI2-THOR, v2 seed 1)", fontsize=11,
                 y=1.0 + 0.4 / figh, va="bottom")
    path = os.path.join(OUT, f"selection_v2_{key}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")

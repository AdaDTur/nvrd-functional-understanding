"""
Summary figures for the v2 static tool-selection runs (episodes/build_selection_v2.py), 2026-12-29: one figure per
factor, written to plots/selection_v2_{canonical,distractors,inspection}.png.

Every model with runs/<model>/selection_v2__static/results.json is included. Replies are re-scored with
static_select.parse_choice, as in analyze_v2.py. Each bar is 100% of a condition's episodes, split by what the model
chose: the target (the version made for the task), the canonical tool, a distractor, or "none".
Except where a panel says otherwise, episodes whose target is the canonical tool are left out (the model always gets
those right), and the distractor and inspection figures use canonical-absent episodes only.
2026-12-31: also v4 (six inspection conditions, see INSP) and RoboCasa renders.
Usage (from nvrd/): venv_vlm/bin/python embodied/thor/plot_v2.py [--episodes selection_v4] [--sim thor|robocasa] [--out dir]
"""
import argparse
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

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", default="selection_v4", help="episodes file stem")
ap.add_argument("--sim", default="thor", choices=["thor", "robocasa"])
ap.add_argument("--out", default=os.path.join(ROOT, "plots"))
args = ap.parse_args()
OUT, STEM = args.out, args.episodes
RUN = STEM + "__static" + ("" if args.sim == "thor" else "_robocasa")
SIM = {"thor": "AI2-THOR", "robocasa": "RoboCasa"}[args.sim]
OUTS = ["target", "canonical", "distractor", "none"]
COLOURS = {"target": "#257de0", "canonical": "#f47230", "distractor": "#00b894", "none": "#f2a600"}
# 2026-12-31 (user): as little text as possible (slides)
LABELS = {"target": "Target", "canonical": "Canonical", "distractor": "Distractor", "none": "None"}
NAMES = {"anthropic_claude-haiku-5.5": "Haiku", "openai_gpt-5.6-terra": "Terra",
         "qwen_qwen4-35b-a3b": "Qwen4", "openai_gpt-5.6-luna": "Luna",
         "z-ai_glm-5.4": "GLM-5.4",
         "Qwen_Qwen4-35B-A3B": "Qwen4", "zai-org_GLM-5.4": "GLM-5.4"}
# 2026-12-29 (user): break down by edit type only, not by level (each level holds different objects)
EDITS = [("original", "Original"), ("add", "Addition"), ("remove", "Removal"), ("deform", "Deformation")]
edit = lambda r: r["target_version"].rstrip("0123456789")  # noqa: E731  remove3 -> remove

eps = {e["id"]: e for e in json.load(open(os.path.join(ROOT, "episodes", STEM + ".json")))}


def load(path):
    rows, raw = [], json.load(open(path))
    for r in raw:
        if "error" in r:  # e.g. a layout the simulator could not render: left out
            continue
        ep = eps[r["episode"]]
        c = parse_choice(r.get("raw") or "")
        asset = r["letters"].get(c) if c and c != "NONE" else None
        out = ("unparsed" if c is None else "none" if c == "NONE" else "target" if asset == ep["target"]
               else "canonical" if asset == ep["canonical"] else "distractor")
        rows.append({**ep, "out": out, "cond": ep["id"].split("__")[-1]})
    return rows, len(raw)


models = []
for p in sorted(glob.glob(os.path.join(ROOT, "runs", "*", RUN, "results.json"))):
    d = p.split(os.sep)[-3]
    rows, n_run = load(p)
    if n_run < len(eps):
        print(f"{d}: {n_run}/{len(eps)} episodes so far, left out until its run is complete")
        continue
    models.append((NAMES.get(d, d), rows))

if not models:
    sys.exit(f"no complete {RUN} run yet")
novel = lambda r: r["target_version"] != "canonical"  # noqa: E731
absent = lambda r: novel(r) and not r["canonical_present"]  # noqa: E731
present = lambda r: novel(r) and r["canonical_present"]  # noqa: E731
# inspection conditions = episode id suffix (episodes/build_selection_v2.py INSPECT_CONDITIONS); only those in the file
INSP = [(c, n) for c, n in [("insp0", "None"), ("insp1", "Object"), ("inspOo", "Object (opt.)"),
                            ("inspPo", "Parts (opt.)"), ("inspPf", "Parts"), ("inspBf", "Object + parts")]
        if any(e["id"].endswith("__" + c) for e in eps.values())]
TYPES = [("familiar", "Familiar"), ("mixed", "Mixed"), ("novel", "Novel")]
HAS_EDITS = [(v, n) for v, n in EDITS if any(edit(e) == v for e in eps.values())]
GAP = None  # space between groups of rows
CANON = [("Present", present), ("Absent", absent)]
cond_is = lambda b: (lambda r: r["cond"] == b)  # noqa: E731
both = lambda f, g: (lambda r: f(r) and g(r))  # noqa: E731
nd = lambda n: (lambda r: r["n_distractors"] == n)  # noqa: E731
dt = lambda t: (lambda r: r["distractor_type"] == t)  # noqa: E731
ed = lambda v: (lambda r: edit(r) == v)  # noqa: E731


def grouped(outer, inner, base=lambda r: True):
    """rows "<outer>, <inner>" with a gap between outer groups"""
    rows = []
    for on, of in outer:
        rows += [(f"{on}, {inn}", both(base, both(of, inf))) for inn, inf in inner] + [GAP]
    return rows[:-1]


INSPS = [(n, cond_is(c)) for c, n in INSP]
NDS = [(f"{n}", nd(n)) for n in (0, 2, 4)]
TYPS = [(n, dt(t)) for t, n in TYPES]
EDS = [(n, ed(v)) for v, n in HAS_EDITS]
# (file key, [(panel title, rows)], panels side by side?)  -- detailed figures, then one-factor summaries for slides
FIGURES = [
    ("canonical", [("Canonical tool", CANON), ("Canonical tool × edit", grouped(EDS, CANON))], False),
    ("distractors", [("# distractors", [(n, both(absent, f)) for n, f in NDS]),
                     ("Distractor type", [(n, both(absent, f)) for n, f in TYPS]),
                     ("# × type", [("0", both(absent, nd(0))), GAP] + grouped(NDS[1:], TYPS, absent))], False),
    ("inspection", [("Inspection, canonical present / absent", grouped([("Present", present), ("Absent", absent)], INSPS)),
                    ("Inspection × # distractors", grouped(NDS, INSPS, absent)),
                    ("Inspection × edit", grouped(EDS, INSPS, absent))], False),
    ("summary_canonical", [("Canonical tool", CANON)], False),
    ("summary_distractors", [("# distractors", [(n, both(absent, f)) for n, f in NDS]),
                             ("Distractor type", [(n, both(absent, f)) for n, f in TYPS])], True),
    ("summary_inspection", [("Inspection", [(n, both(absent, f)) for n, f in INSPS])], False),
    ("summary_edit", [("Edit type", [(n, both(absent, f)) for n, f in EDS])], False),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
nm = len(models)
PAIR = nm + 0.35 * (nm > 1)  # height of one condition (its model bars + spacing)
for key, panels, side in FIGURES:
    size = lambda rows: sum(PAIR if r else 0.6 for r in rows)  # noqa: E731
    sizes = [size(rows) for _, rows in panels]
    if side:
        fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 0.3 * max(sizes) + 1.0), squeeze=False)
        axes = axes[0]
    else:
        fig, axes = plt.subplots(len(panels), 1, figsize=(6.5, 0.8 * len(panels) + 0.3 * sum(sizes) + 0.4),
                                 squeeze=False, gridspec_kw={"height_ratios": sizes})
        axes = axes[:, 0]
    used = set()
    for ax, (title, conds), H in zip(axes, panels, sizes if not side else [max(sizes)] * len(panels)):
        y, ticks, labels = 0, [], []
        for cond in conds:
            if cond is GAP:
                y += 0.6
                continue
            name, f = cond
            y0, ns = y, []
            for mi, (mname, rows) in enumerate(models):
                v = [r["out"] for r in rows if f(r)]
                ns.append(len(v))
                left = 0
                for o in OUTS:
                    w = 100 * v.count(o) / len(v) if v else 0
                    if w:
                        used.add(o)
                        ax.barh(y, w, left=left, height=0.8, color=COLOURS[o], edgecolor="white", linewidth=1.5)
                        if w >= 5:  # every segment wide enough to hold its number (2026-12-31, user)
                            ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=8.5,
                                    color="#191919" if o == "none" else "white")
                    left += w
                if key == "summary_canonical":  # accuracy: the target or the canonical tool (both made for the task)
                    k = v.count("target") + v.count("canonical")
                    ax.text(101.5, y, f"{100 * k / len(v):.0f}% correct ({k}/{len(v)})", va="center",
                            fontsize=8.5, color="#191919")
                ticks.append(y)
                labels.append(mname if nm > 1 else "")
                y += 1
            xl, yc = -0.13 if nm > 1 else -0.02, (y0 + y - 1) / 2
            ax.text(xl, yc - 0.12, name, ha="right", va="bottom", fontsize=10, color="#191919",
                    transform=ax.get_yaxis_transform())
            runs = f"{ns[0]}" if len(set(ns)) == 1 else " / ".join(map(str, ns))
            ax.text(xl, yc - 0.02, f"({runs} runs)", ha="right", va="top", fontsize=7.5, color="#666666",
                    transform=ax.get_yaxis_transform())
            y += 0.35 * (nm > 1)
        ax.set_ylim(H - 0.5, -0.5)  # same bar thickness in every panel
        ax.set_yticks(ticks, labels, fontsize=8.5)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", x=-0.13 if nm > 1 else 0)
        for s_ in ("top", "right", "left"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(axis="y", length=0)
    shown = [o for o in OUTS if o in used]
    fig.tight_layout(h_pad=1.2, w_pad=6)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=COLOURS[o]) for o in shown], [LABELS[o] for o in shown],
               loc="lower center", ncol=len(shown), frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
    path = os.path.join(OUT, f"{RUN.replace('__static', '')}_{key}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")

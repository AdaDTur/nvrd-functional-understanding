"""
Slide summaries for the static tool-selection runs (episodes/build_selection_v2.py), 2026-12-31: one figure per factor,
plots/<episodes stem>_summary_{canonical,distractors,inspection,edit}.png, AI2-THOR (left) and RoboCasa (right) side by
side, every model with a complete run.

Runs: runs/<model>/<stem>__static/results.json (AI2-THOR), runs/<model>/<stem>__static_robocasa/results.json (RoboCasa).
Replies are re-scored with static_select.parse_choice. Each bar is 100% of a condition's episodes, split by what the
model chose: the target (the version made for the task), the canonical tool, a distractor, or "none". Episodes whose
target is the canonical tool are left out, and all figures but the canonical one use canonical-absent episodes only.
Episodes with an "error" (a layout the simulator could not render, a request the provider refused) are left out.
The canonical figure also gives each model's accuracy (target or canonical = correct).
2026-12-31 (user): only these summaries, as little text as possible; inspection conditions are pooled elsewhere.
Usage (from nvrd/): venv_vlm/bin/python embodied/thor/plot_v2.py [--episodes selection_v4] [--out dir]
"""
import argparse
import glob
import json
import os
import re  # noqa: F401  (parse_choice)
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, "static_select.py")).read()
exec(src[src.index("def parse_choice"):src.index("def sheet")])  # parse_choice without importing THOR

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", default="selection_v4", help="episodes file stem")
ap.add_argument("--out", default=os.path.join(ROOT, "plots"))
args = ap.parse_args()
OUT, STEM = args.out, args.episodes
SIMS = [("AI2-THOR", "__static"), ("RoboCasa", "__static_robocasa")]
OUTS = ["target", "canonical", "distractor", "none"]
COLOURS = {"target": "#257de0", "canonical": "#f47230", "distractor": "#00b894", "none": "#f2a600"}
LABELS = {"target": "Target", "canonical": "Canonical", "distractor": "Distractor", "none": "None"}
# display name, in plotting order (closed models, then open)
NAMES = {"openai_gpt-5.6-terra": "Terra", "anthropic_claude-haiku-5.5": "Haiku", "z-ai_glm-5.4": "GLM-5.4",
         "qwen_qwen4-35b-a3b": "Qwen4"}
# 2026-12-29 (user): break down by edit type only, not by level (each level holds different objects)
EDITS = [("original", "Original"), ("add", "Addition"), ("remove", "Removal"), ("deform", "Deformation")]
edit = lambda r: r["target_version"].rstrip("0123456789")  # noqa: E731  remove3 -> remove

eps = {e["id"]: e for e in json.load(open(os.path.join(ROOT, "episodes", STEM + ".json")))}


def load(path):
    rows, raw = [], json.load(open(path))
    for r in raw:
        if "error" in r:
            continue
        ep = eps[r["episode"]]
        c = parse_choice(r.get("raw") or "")
        asset = r["letters"].get(c) if c and c != "NONE" else None
        out = ("unparsed" if c is None else "none" if c == "NONE" else "target" if asset == ep["target"]
               else "canonical" if asset == ep["canonical"] else "distractor")
        rows.append({**ep, "out": out, "cond": ep["id"].split("__")[-1]})
    return rows, len(raw)


order = lambda d: list(NAMES).index(d) if d in NAMES else len(NAMES)  # noqa: E731
models = {}  # sim -> [(name, rows)]
for sim, suffix in SIMS:
    models[sim] = []
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "*", STEM + suffix, "results.json")),
                    key=lambda p: order(p.split(os.sep)[-3])):
        d = p.split(os.sep)[-3]
        rows, n_run = load(p)
        if n_run < len(eps):
            print(f"{sim} {d}: {n_run}/{len(eps)} episodes so far, left out until its run is complete")
            continue
        models[sim].append((NAMES.get(d, d), rows))
SIMS = [(s, x) for s, x in SIMS if models[s]]
if not SIMS:
    sys.exit("no complete run yet")

novel = lambda r: r["target_version"] != "canonical"  # noqa: E731
absent = lambda r: novel(r) and not r["canonical_present"]  # noqa: E731
present = lambda r: novel(r) and r["canonical_present"]  # noqa: E731
both = lambda f, g: (lambda r: f(r) and g(r))  # noqa: E731
INSP = [(c, n) for c, n in [("insp0", "None"), ("insp1", "Object"), ("inspOo", "Object (opt.)"),
                            ("inspPo", "Parts (opt.)"), ("inspPf", "Parts"), ("inspBf", "Object + parts")]
        if any(e["id"].endswith("__" + c) for e in eps.values())]
TYPES = [("familiar", "Familiar"), ("mixed", "Mixed"), ("novel", "Novel")]
# 2026-12-31 (user): slide SUMMARIES only -- every model and both simulators pooled, one bar per condition level
POOL = [r for sim, _ in SIMS for _, rows in models[sim] for r in rows]
# (file key, title, [(group caption or None, [(condition, filter)])])
SUMMARY = [
    ("canonical", "Canonical tool", [(None, [("Present", present), ("Absent", absent)])]),
    ("distractors", "Distractors", [
        ("Number", [(f"{n}", both(absent, lambda r, n=n: r["n_distractors"] == n)) for n in (0, 2, 4)]),
        ("Type (2 or 4 distractors)", [(nm_, both(absent, lambda r, t=t: r["distractor_type"] == t))
                                       for t, nm_ in TYPES])]),
    ("inspection", "Inspection", [(None, [(n.replace(" + ", "\n+ ").replace(" (opt.)", "\n(optional)"),
                                           both(absent, lambda r, c=c: r["cond"] == c)) for c, n in INSP])]),
    ("edit", "Edit type", [(None, [(n, both(absent, lambda r, v=v: edit(r) == v)) for v, n in EDITS
                                   if any(edit(e) == v for e in eps.values())])]),
]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#666666",
                     "xtick.color": "#191919", "ytick.color": "#666666"})
for key, xtitle, groups in SUMMARY:
    xs, conds, captions, x = [], [], [], 0.0
    for caption, cs in groups:  # groups side by side, a gap between them
        gx = []
        for c in cs:
            xs.append(x); gx.append(x); conds.append(c); x += 1
        captions.append((caption, sum(gx) / len(gx)))
        x += 0.6
    fig, ax = plt.subplots(figsize=(1.15 * (x - 0.6) + (3.0 if key == "canonical" else 1.4), 3.4))
    lines = max(n.count("\n") for n, _ in conds)
    stacked = key == "canonical"  # present: the canonical tool is also correct, so show what was chosen
    used = set()
    for x, (name, f) in zip(xs, conds):
        v = [r["out"] for r in POOL if f(r)]
        bottom = 0
        for o in (OUTS if stacked else ["target"]):
            h = 100 * v.count(o) / len(v)
            if h:
                used.add(o)
                ax.bar(x, h, bottom=bottom, width=0.62, color=COLOURS[o], edgecolor="white", linewidth=1.5, zorder=3)
                if stacked and h >= 5:
                    ax.text(x, bottom + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=9,
                            color="#191919" if o == "none" else "white", zorder=4)
            bottom += h
        if stacked:
            k = v.count("target") + v.count("canonical")
            top, lab = 100, f"{100 * k / len(v):.0f}% correct"
        else:
            top, lab = 100 * v.count("target") / len(v), f"{100 * v.count('target') / len(v):.0f}%"
        ax.text(x, top + 2, lab, ha="center", va="bottom", fontsize=9 if stacked else 10, color="#191919", fontweight="bold")
        ax.text(x, -0.13 - 0.08 * lines, f"({len(v)} runs)", ha="center", va="top", fontsize=7, color="#666666",
                transform=ax.get_xaxis_transform())
    ax.set_xticks(xs, [n for n, _ in conds], fontsize=10)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    for caption, cx in captions:
        if caption and len(captions) > 1:
            ax.text(cx, -0.27 - 0.08 * lines, caption, ha="center", va="top", fontsize=10, color="#191919",
                    fontweight="bold", transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8, zorder=0)
    ax.set_ylabel("% of episodes" if stacked else "% chose target", fontsize=10, color="#666666")
    ax.set_title(xtitle, loc="left", fontsize=12, fontweight="bold")
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(axis="both", length=0)
    if stacked:
        shown = [o for o in OUTS if o in used]
        ax.legend([plt.Rectangle((0, 0), 1, 1, color=COLOURS[o]) for o in shown], [LABELS[o] for o in shown],
                  loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, handlelength=1.2)
    fig.tight_layout()
    path = os.path.join(OUT, f"{STEM}_summary_{key}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")

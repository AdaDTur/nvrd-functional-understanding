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
# (file key, [(factor title, [(condition, filter)])], show accuracy)
FIGURES = [
    ("canonical", [("Canonical tool", [("Present", present), ("Absent", absent)])], True),
    ("distractors", [("# distractors", [(f"{n}", both(absent, lambda r, n=n: r["n_distractors"] == n))
                                        for n in (0, 2, 4)]),
                     ("Distractor type", [(nm_, both(absent, lambda r, t=t: r["distractor_type"] == t))
                                          for t, nm_ in TYPES])], False),
    ("inspection", [("Inspection", [(n, both(absent, lambda r, c=c: r["cond"] == c)) for c, n in INSP])], False),
    ("edit", [("Edit type", [(n, both(absent, lambda r, v=v: edit(r) == v)) for v, n in EDITS
                             if any(edit(e) == v for e in eps.values())])], False),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
for key, factors, acc in FIGURES:
    nm = max(len(models[s]) for s, _ in SIMS)
    sizes = [sum(nm + 0.5 for _ in conds) for _, conds in factors]
    ncol = len(SIMS)
    fig, axes = plt.subplots(len(factors), ncol, squeeze=False, gridspec_kw={"height_ratios": sizes},
                             figsize=(5.0 * ncol + (1.6 if acc else 0), 0.3 * sum(sizes) + 0.9 * len(factors) + 0.3))
    used = set()
    for fi, (ftitle, conds) in enumerate(factors):
        for si, (sim, _) in enumerate(SIMS):
            ax = axes[fi, si]
            y, ticks, labels = 0, [], []
            for name, f in conds:
                y0, ns = y, []
                for mname, rows in models[sim]:
                    v = [r["out"] for r in rows if f(r)]
                    ns.append(len(v))
                    left = 0
                    for o in OUTS:
                        w = 100 * v.count(o) / len(v) if v else 0
                        if w:
                            used.add(o)
                            ax.barh(y, w, left=left, height=0.8, color=COLOURS[o], edgecolor="white", linewidth=1.5)
                            if w >= 5:
                                ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=8,
                                        color="#191919" if o == "none" else "white")
                        left += w
                    if acc:
                        k = v.count("target") + v.count("canonical")
                        ax.text(101.5, y, f"{100 * k / len(v):.0f}% ({k}/{len(v)})", va="center", fontsize=8,
                                color="#191919")
                    ticks.append(y)
                    labels.append(mname)
                    y += 1
                yc = (y0 + y - 1) / 2
                runs = f"{ns[0]}" if len(set(ns)) == 1 else f"{min(ns)}-{max(ns)}"
                if si == 0:  # condition names on the left column only
                    ax.text(-0.16, yc - 0.12, name, ha="right", va="bottom", fontsize=10, color="#191919",
                            transform=ax.get_yaxis_transform())
                ax.text(-0.16, yc - 0.02 if si == 0 else yc, f"({runs} runs)", ha="right",
                        va="top" if si == 0 else "center", fontsize=7, color="#666666",
                        transform=ax.get_yaxis_transform())
                y += 0.5
            ax.set_ylim(sizes[fi] - 0.5, -0.5)
            ax.set_yticks(ticks, labels, fontsize=8)
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
            ax.set_title(f"{ftitle} · {sim}", loc="left", fontsize=11, fontweight="bold")
            for s_ in ("top", "right", "left"):
                ax.spines[s_].set_visible(False)
            ax.tick_params(axis="y", length=0)
    shown = [o for o in OUTS if o in used]
    fig.tight_layout(h_pad=1.5, w_pad=8 if acc else 5)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=COLOURS[o]) for o in shown], [LABELS[o] for o in shown],
               loc="lower center", ncol=len(shown), frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
    path = os.path.join(OUT, f"{STEM}_summary_{key}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")

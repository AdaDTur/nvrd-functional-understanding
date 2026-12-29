"""
Outcome tables for the v2 tool-selection runs (episodes/build_selection_v2.py), 2026-12-22.

Every reply is re-scored from its raw text with static_select.parse_choice (accepts "none / no acceptable item"), then
each episode is one of: target (the version made for the task), canonical (the task's own canonical, when present),
distractor, none, unparsed. "task-appropriate" = target or canonical.
Usage (from nvrd/): python3 embodied/thor/analyze_v2.py [runs/<model>/selection_v2__static/results.json]
"""
import json
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.realpath(__file__))
src = open(os.path.join(HERE, "static_select.py")).read()
exec(src[src.index("def parse_choice"):src.index("def sheet")])  # parse_choice without importing THOR

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(HERE), "runs", "anthropic_claude-haiku-5.5", "selection_v2__static", "results.json")
eps = {e["id"]: e for e in json.load(open(os.path.join(os.path.dirname(HERE), "episodes", "selection_v2.json")))}
rows = []
for r in json.load(open(path)):
    if "error" in r:
        continue
    ep = eps[r["episode"]]
    c = parse_choice(r.get("raw") or "")
    asset = r["letters"].get(c) if c and c != "NONE" else None
    out = ("unparsed" if c is None else "none" if c == "NONE" else "target" if asset == ep["target"]
           else "canonical" if asset == ep["canonical"] else "distractor")
    rows.append({**{k: ep[k] for k in ("target_version", "n_distractors", "distractor_type", "canonical_present",
                                       "inspect", "task_id")}, "out": out})

OUTS = ["target", "canonical", "distractor", "none", "unparsed"]


def table(key, title, filt=lambda r: True):
    g = defaultdict(list)
    for r in rows:
        if filt(r):
            g[key(r)].append(r["out"])
    print(f"\n{title}")
    print(f"  {'':22s} {'n':>4s} " + " ".join(f"{o:>10s}" for o in OUTS) + f" {'task-appr.':>10s}")
    for k in sorted(g, key=str):
        v = g[k]
        pct = lambda o: 100 * v.count(o) / len(v)  # noqa: E731
        print(f"  {str(k):22s} {len(v):4d} " + " ".join(f"{pct(o):9.0f}%" for o in OUTS)
              + f" {pct('target') + pct('canonical'):9.0f}%")


print(f"{len(rows)} episodes: {path}")
table(lambda r: "all", "Overall")
table(lambda r: r["target_version"], "By target version")
table(lambda r: r["n_distractors"], "By number of distractors")
table(lambda r: r["distractor_type"], "By distractor type")
table(lambda r: r["canonical_present"], "Canonical present (non-canonical targets)", lambda r: r["target_version"] != "canonical")
table(lambda r: r["inspect"], "Forced inspection")
table(lambda r: (r["inspect"], r["target_version"]), "Inspection x target version")
table(lambda r: (r["canonical_present"], r["inspect"]), "Canonical present x inspection (non-canonical targets)",
      lambda r: r["target_version"] != "canonical")
table(lambda r: (r["n_distractors"], r["inspect"]), "Distractors x inspection (canonical absent, non-canonical targets)",
      lambda r: not r["canonical_present"] and r["target_version"] != "canonical")

"""
Whole-trajectory judge for the perturbations: for every object x perturbation, gpt-6-astra sees all six versions at
once (0 = original, 1-5 = perturbation levels, from data/<id>/) and checks
  valid        every level 1-5 shows this kind of perturbation on the same object (clean white background, no text)
  monotonic    no level is LESS perturbed than an earlier one (removed parts don't come back, added parts don't
               vanish, deformation/texture never relax)
  progressive  consecutive levels differ visibly (no two in a row nearly identical)
and lists the levels that break each one.

Output: json/perturbation_trajectory_judgments.json  {"<id>/<folder>": {...}}, also copied to
        prolific-novel-concepts/perturbation-study/trajectory_judgments.json for the review page.
Usage (from nvrd/affordance-test/):
    OPENROUTER_API_KEY=... python3 code/image_generation/judge_trajectories.py            # all objects
    ... judge_trajectories.py hammer_nail --only deform,remove                            # a subset
"""
import base64
import io
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # affordance-test
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "json", "perturbation_trajectory_judgments.json")
STUDY_COPY = os.path.join(os.path.dirname(os.path.dirname(HERE)), "prolific-novel-concepts", "perturbation-study",
                          "trajectory_judgments.json")
PERTURB_MANIFEST = os.path.join(HERE, "json", "affordance_guided_perturbations.json")
JUDGE_MODEL = os.environ.get("PERTURB_JUDGE_MODEL", "openai/gpt-6-astra")
FOLDERS = ["deform", "add", "remove", "texture"]  # style dropped 2026-11-30
WORKERS = 6

DESCRIPTIONS = {
    "deform": "shape deformation: the object's shape is bent, twisted, stretched or reshaped, more strongly at each level",
    "add": "part addition: new parts are added to the object, accumulating from level to level",
    "remove": "part removal: parts of the object are erased, accumulating, until about 90% of it is gone at level 5",
    "texture": "texture shift: the object's surface changes progressively toward a {texture} texture",
}
PROMPT = (
    "The {n} images show one object in a gradual perturbation sequence, in order: image 1 is version 0 (the "
    "original), image 2 is version 1, ... image 6 is version 5 (the strongest perturbation). The intended "
    "perturbation is {desc}.\n\nCheck the sequence as a whole:\n"
    "1. valid: every version 1-5 shows this kind of perturbation applied to the same object (not a different kind of "
    "change, not a different object), on a plain white background, with no text.\n"
    "2. monotonic: no version is LESS perturbed than an earlier one. For removal, no removed part comes back; for "
    "addition, no added part disappears; for deformation, the deformation never relaxes toward the original; for "
    "texture, the texture never gets weaker.\n"
    "3. progressive: each version differs visibly from the one before it (no two consecutive versions nearly "
    "identical).\n\nFor each, list the version numbers (1-5) that break it. "
    'Respond with JSON only: {{"valid": {{"ok": true, "bad_levels": [], "reason": "..."}}, '
    '"monotonic": {{"ok": true, "bad_levels": [], "reason": "..."}}, '
    '"progressive": {{"ok": true, "bad_levels": [], "reason": "..."}}, "verdict": "PASS or FAIL", '
    '"summary": "one sentence"}}'
)


def data_url(path: str) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((512, 512))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def textures() -> dict:
    if not os.path.isfile(PERTURB_MANIFEST):
        return {}
    return {r["id"]: (r.get("perturbations", {}).get("texture_shift") or {}).get("texture")
            for r in json.load(open(PERTURB_MANIFEST))}


def judge(key: str, oid: str, folder: str, texture: str) -> dict:
    files = [os.path.join(DATA, oid, f"{oid}.png")] + [os.path.join(DATA, oid, folder, f"{k}.png") for k in range(1, 6)]
    desc = DESCRIPTIONS[folder].format(texture=texture or "new")
    content = [{"type": "image_url", "image_url": {"url": data_url(f)}} for f in files]
    content.append({"type": "text", "text": PROMPT.format(n=len(files), desc=desc)})
    for attempt in range(4):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=300,
                              headers={"Authorization": f"Bearer {key}"},
                              json={"model": JUDGE_MODEL, "max_tokens": 4000,
                                    "messages": [{"role": "user", "content": content}]})
            if r.status_code == 200:
                t = r.json()["choices"][0]["message"].get("content") or ""
                out = json.loads(t[t.find("{"):t.rfind("}") + 1])
                checks = [out.get(k, {}) for k in ("valid", "monotonic", "progressive")]
                out["ok"] = all(c.get("ok") for c in checks)
                out["bad_levels"] = sorted({lv for c in checks for lv in (c.get("bad_levels") or [])})
                return out
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5 * (attempt + 1))
    return {"ok": None, "error": "judge call failed"}


def main():
    key = os.environ.get("OPENROUTER_API_KEY") or sys.exit("set OPENROUTER_API_KEY")
    args = sys.argv[1:]
    only = FOLDERS
    if "--only" in args:
        i = args.index("--only")
        only, args = args[i + 1].split(","), args[:i] + args[i + 2:]
    ids = args or sorted(d for d in os.listdir(DATA) if os.path.isfile(os.path.join(DATA, d, f"{d}.png")))
    tex = textures()
    jobs = [(o, f) for o in ids for f in only
            if all(os.path.isfile(os.path.join(DATA, o, f, f"{k}.png")) for k in range(1, 6))]
    results = json.load(open(OUT)) if os.path.isfile(OUT) else {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for (o, f), res in zip(jobs, pool.map(lambda j: judge(key, j[0], j[1], tex.get(j[0])), jobs)):
            results[f"{o}/{f}"] = res
            flag = "PASS" if res.get("ok") else ("ERROR" if res.get("ok") is None else f"FAIL levels {res['bad_levels']}")
            print(f"  {o:16s} {f:8s} {flag}  {res.get('summary', res.get('error', ''))[:110]}", flush=True)
    json.dump(results, open(OUT, "w"), indent=2)
    if os.path.isdir(os.path.dirname(STUDY_COPY)):
        shutil.copy(OUT, STUDY_COPY)
    n_fail = sum(1 for k, v in results.items() if v.get("ok") is False)
    print(f"{len(results)} sequences judged, {n_fail} flagged -> {OUT}")


if __name__ == "__main__":
    main()

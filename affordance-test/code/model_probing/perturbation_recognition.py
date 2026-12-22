"""
Model recognition along the perturbation sequences: at which level does each model stop recognising what an
affordance-guided object is for?

Sequences: the object x perturbation sequences the user accepted on the review page (verdict "good" in
json/perturbation_review_verdicts.json) whose images have not changed since that verdict (any level image newer
than the verdict's saved_at makes it unreviewed, so it is left out).

Trials: every distinct image (each object's original = level 0, once, plus levels 1-5 of each accepted sequence)
is shown on its own to each model, in one shuffled order across all objects and levels; the model picks the task
the object is designed for from the full bank of tasks (SCENARIOS, all ~30, shuffled per trial). A pick is correct
if it is the object's own task.

Per model x sequence:
  correct[k]         level k (0-5) answered correctly
  last_recognised    the highest k with levels 0..k all correct; -1 if even the original is missed

Models (MODELS; override with PERT_RECOG_MODELS): non-GPT, not the perturbation judge (gpt-6-astra), and not the
labelers that filtered the objects at generation time (claude-haiku-5.5, grok-4.7, mistral-medium-3-5), since level
0 passed their test by construction. Claude Sonnet 5.5 shares a provider with Haiku but is a different model.

Outputs: json/perturbation_model_recognition.json, copied to
         prolific-novel-concepts/perturbation-study/model_recognition.json for the review page
Usage (from nvrd/affordance-test/): OPENROUTER_API_KEY=... ../venv/bin/python code/model_probing/perturbation_recognition.py
       (incremental: only sequences not scored before are queried; add --all to redo everything;
        --every_sequence scores all sequences, ignoring the review verdicts;
        --redo deform,roll_dough/add re-queries those sequences after their images changed)
"""
import base64
import datetime
import json
import os
import random
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, os.path.join(HERE, "code", "image_generation"))
from generate_affordance_guided import SCENARIOS  # noqa: E402

DATA = os.path.join(HERE, "data")
VERDICTS = os.path.join(HERE, "json", "perturbation_review_verdicts.json")
OUT = os.path.join(HERE, "json", "perturbation_model_recognition.json")
SITE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "prolific-novel-concepts", "perturbation-study",
                    "model_recognition.json")
FOLDERS = ["deform", "add", "remove", "texture"]  # style dropped 2026-11-30
MODELS = os.environ.get("PERT_RECOG_MODELS",
                        "google/gemini-3.8-flash,anthropic/claude-sonnet-5.5,z-ai/glm-5v-turbo").split(",")
# Llama 4 Maverick was replaced by Claude Sonnet 5.5 (user, 2026-11-30): it missed the hammer and screwdriver originals,
# recognised later levels but not level 0 on 15/55 sequences, and fell back on the same unrelated answers.
REASONING = {"google/gemini-3.8-flash": {"effort": "low"}}  # Gemini rejects requests without reasoning
PROMPT = ("This image shows one object on a white background. Which ONE of the following tasks is this object "
          "designed for? Judge only from its shape, parts and materials.\n\n{options}\n\n"
          'Respond with JSON only: {{"choice": <number>}}')
SEED = 20261127
WORKERS = 8


def accepted_sequences() -> list:
    verdicts = json.load(open(VERDICTS))
    keep, stale = [], []
    for key, v in sorted(verdicts.items()):
        if v.get("verdict") != "good":
            continue
        oid, folder = key.split("/")
        saved = datetime.datetime.fromisoformat(v["saved_at"].replace("Z", "+00:00")).timestamp()
        files = [os.path.join(DATA, oid, folder, f"{k}.png") for k in range(1, 6)]
        if not all(os.path.isfile(f) for f in files):
            continue
        (stale if max(os.path.getmtime(f) for f in files) > saved else keep).append((oid, folder))
    return keep, stale


def ask(model: str, png: bytes, options: list) -> int:
    text = PROMPT.format(options="\n".join(f"{i + 1}. {t}" for i, t in enumerate(options)))
    body = {"model": model, "max_tokens": 2000, "messages": [{"role": "user", "content": [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]}]}
    if model in REASONING:
        body["reasoning"] = REASONING[model]
    for attempt in range(4):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=300,
                              headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
            if r.status_code == 200:
                t = r.json()["choices"][0]["message"].get("content") or ""
                m = re.search(r'"choice"\s*:\s*"?(\d+)', t) or re.search(r"\b(\d+)\b", t)
                if m and 1 <= int(m.group(1)) <= len(options):
                    return int(m.group(1))
            elif r.status_code in (401, 402, 403):
                sys.exit(f"{model}: HTTP {r.status_code} {r.text[:200]}")
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    return 0


def main():
    seqs, stale = accepted_sequences()
    if "--every_sequence" in sys.argv:  # user, 2026-11-27: score every sequence, whatever its review state
        seqs = sorted({(d, f) for d in os.listdir(DATA) for f in FOLDERS
                       if all(os.path.isfile(os.path.join(DATA, d, f, f"{k}.png")) for k in range(1, 6))})
        stale = []
    print(f"{len(seqs)} accepted sequences; left out (changed since review): {['/'.join(s) for s in stale]}")
    task_of = {oid: SCENARIOS[oid][0] for oid, _ in seqs}
    bank = sorted({t for t, _, _ in SCENARIOS.values()})
    # incremental (2026-11-27): keep earlier trials of sequences still accepted, query only the new sequences;
    # each object's original (level 0) is queried once and reused. --all redoes everything.
    prev = [] if "--all" in sys.argv or not os.path.isfile(OUT) else json.load(open(OUT))["trials"]
    accepted = {f"{o}/{f}" for o, f in seqs}
    prev = [t for t in prev if t["model"] in MODELS and
            (t["perturbation"] == "original" or f"{t['object']}/{t['perturbation']}" in accepted)]
    # --redo deform,roll_dough/add (2026-12-18): drop earlier trials of these sequences (a perturbation folder for every
    # object, or object/folder) because their images were regenerated
    if "--redo" in sys.argv:
        redo = sys.argv[sys.argv.index("--redo") + 1].split(",")
        hit = lambda t: t["perturbation"] in redo or f"{t['object']}/{t['perturbation']}" in redo
        print(f"--redo {redo}: dropping {sum(map(hit, prev))} earlier trials")
        prev = [t for t in prev if not hit(t)]
    have = {(t["model"], t["object"], t["perturbation"], t["level"]) for t in prev}
    images = {(oid, "original", 0): os.path.join(DATA, oid, f"{oid}.png") for oid in task_of}
    for oid, folder in seqs:
        for k in range(1, 6):
            images[(oid, folder, k)] = os.path.join(DATA, oid, folder, f"{k}.png")

    rng = random.Random(SEED)
    trials = []
    for model in MODELS:
        order = list(images)
        rng.shuffle(order)  # all objects and levels interleaved
        order = [k for k in order if (model, *k) not in have]
        for pos, key in enumerate(order):
            opts = bank[:]
            rng.shuffle(opts)
            trials.append({"model": model, "position": pos, "object": key[0], "perturbation": key[1],
                           "level": key[2], "options": opts})
    print(f"{len(images)} images x {len(MODELS)} models: {len(trials)} new trials, {len(prev)} kept from the last run")

    def run(t):
        n = ask(t["model"], open(images[(t["object"], t["perturbation"], t["level"])], "rb").read(), t["options"])
        t["choice"] = t["options"][n - 1] if n else None
        t["correct"] = t["choice"] == task_of[t["object"]]
        return t

    with ThreadPoolExecutor(WORKERS) as ex:
        done = list(ex.map(run, trials))
    for t in done:
        del t["options"]
    done = prev + done

    hit = {(t["model"], t["object"], t["perturbation"], t["level"]): t["correct"] for t in done}
    results = {}
    for model in MODELS:
        name = model.split("/")[-1]
        for oid, folder in seqs:
            correct = [hit[(model, oid, "original", 0)]] + [hit[(model, oid, folder, k)] for k in range(1, 6)]
            last = -1
            for k, c in enumerate(correct):
                if not c:
                    break
                last = k
            results.setdefault(f"{oid}/{folder}", {})[name] = {"correct": correct, "last_recognised": last}
    out = {"models": [m.split("/")[-1] for m in MODELS], "bank_size": len(bank), "seed": SEED,
           "sequences": results, "left_out_changed_since_review": ["/".join(s) for s in stale], "trials": done}
    json.dump(out, open(OUT, "w"), indent=1)
    if os.path.isdir(os.path.dirname(SITE)):
        shutil.copy(OUT, SITE)
    print(f"-> {OUT}" + (f" and {SITE}" if os.path.isdir(os.path.dirname(SITE)) else ""))
    for model in out["models"]:
        lr = [r[model]["last_recognised"] for r in results.values()]
        orig = sum(hit[(m, o, "original", 0)] for m in MODELS if m.endswith(model) for o in task_of)
        print(f"  {model:22s} originals correct {orig}/{len(task_of)}  mean last recognised {sum(lr) / len(lr):.2f}")


if __name__ == "__main__":
    main()

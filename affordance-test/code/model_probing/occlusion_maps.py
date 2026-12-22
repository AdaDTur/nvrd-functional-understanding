"""
Occlusion maps for the perturbation-recognition models: which parts of each original object image the models need
in order to recognise what it is for (a black-box stand-in for attention; the models are API-only).

Two methods (--method):
  keep (default since 2026-12-02)  show ONLY a KEEP x KEEP-cell window of the image (everything else erased to white);
        a cell's score = the share of windows containing it for which the model still picked the correct task, i.e.
        which regions are enough on their own. Added because the hide method found almost nothing: hiding 1/9 of the
        image broke recognition on only 4-13 of 230 masked images per model.
  hide  the method below (first run, 2026-12-02; its results were deleted).

For each object's original image (data/<id>/<id>.png) a GRID x GRID grid is laid over the image and a white mask
(the background colour, so the region is erased) covering a MASK x MASK block of cells slides over it with stride 1
((GRID - MASK + 1)^2 masks). Masks that cover only background are skipped. Each model is asked the same question as
in perturbation_recognition.py (pick the task from the full task bank, options shuffled per call) for every masked
image. A cell's importance = the share of the masks covering it for which the model no longer picked the correct task
(cells under only skipped masks get 0). The unmasked original is asked too (baseline_correct).

Models: perturbation_recognition.MODELS (Gemini 3.8 Flash, Claude Sonnet 5.5, GLM-5V Turbo).
Outputs: json/occlusion_maps.json, copied to prolific-novel-concepts/perturbation-study/occlusion_maps.json
Usage (from nvrd/affordance-test/): OPENROUTER_API_KEY=... ../venv/bin/python code/model_probing/occlusion_maps.py [--method=hide] [ids...]
       ... --perturbations    maps for levels 1-5 of deform/add/remove, added under objects[id]["levels"]["<pert>/<k>"]
"""
import io
import json
import os
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, os.path.join(HERE, "code", "model_probing"))
sys.path.insert(0, os.path.join(HERE, "code", "image_generation"))
import perturbation_recognition as pr  # noqa: E402
from generate_affordance_guided import SCENARIOS  # noqa: E402

GRID, MASK, KEEP = 6, 2, 3
METHOD = "hide" if "--method=hide" in sys.argv else "keep"
SIZE = 768  # images are sent at this size
OUT = os.path.join(HERE, "json", "occlusion_maps.json")
SITE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "prolific-novel-concepts", "perturbation-study",
                    "occlusion_maps.json")
SEED = 20261202


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def masks_for(img: Image.Image) -> list:
    """[(row, col, png)] for every mask position that covers some of the object."""
    a = np.asarray(img.convert("L"))
    cell = SIZE / GRID
    out = []
    for r in range(GRID - MASK + 1):
        for c in range(GRID - MASK + 1):
            y0, y1, x0, x1 = int(r * cell), int((r + MASK) * cell), int(c * cell), int((c + MASK) * cell)
            if (a[y0:y1, x0:x1] < 235).mean() < 0.01:  # only background under this mask
                continue
            m = img.copy()
            m.paste((255, 255, 255), (x0, y0, x1, y1))
            out.append((r, c, png_bytes(m)))
    return out


def windows_for(img: Image.Image) -> list:
    """[(row, col, png)]: the image with everything outside a KEEP x KEEP-cell window erased to white, for every
    window position that contains some of the object."""
    a = np.asarray(img.convert("L"))
    cell = SIZE / GRID
    out = []
    for r in range(GRID - KEEP + 1):
        for c in range(GRID - KEEP + 1):
            y0, y1, x0, x1 = int(r * cell), int((r + KEEP) * cell), int(c * cell), int((c + KEEP) * cell)
            if (a[y0:y1, x0:x1] < 235).mean() < 0.01:  # only background in this window
                continue
            m = Image.new("RGB", img.size, (255, 255, 255))
            m.paste(img.crop((x0, y0, x1, y1)), (x0, y0))
            out.append((r, c, png_bytes(m)))
    return out


def score_jobs(done: list, oid: str, model: str) -> dict:
    """Importance grid and per-window record for one (image, model) from its finished window calls."""
    size = KEEP if METHOD == "keep" else MASK
    hits, counts, masks = np.zeros((GRID, GRID)), np.zeros((GRID, GRID)), []
    for j in done:
        score = (1.0 if j["correct"] else 0.0) if METHOD == "keep" else (0.0 if j["correct"] else 1.0)
        hits[j["r"]:j["r"] + size, j["c"]:j["c"] + size] += score
        counts[j["r"]:j["r"] + size, j["c"]:j["c"] + size] += 1
        masks.append({"r": j["r"], "c": j["c"], "correct": j["correct"], "choice": j["choice"]})
    imp = np.divide(hits, counts, out=np.zeros_like(hits), where=counts > 0)
    return {"importance": np.round(imp, 3).tolist(), "masks": masks}


def main():
    ids = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(
        d for d in os.listdir(pr.DATA) if os.path.isfile(os.path.join(pr.DATA, d, f"{d}.png")))
    perturbations = "--perturbations" in sys.argv
    bank = sorted({t for t, _, _ in SCENARIOS.values()})
    rng = random.Random(SEED + (1 if perturbations else 0))

    # images to map: the originals (default), or every level 1-5 of the deform/add/remove sequences (--perturbations,
    # added 2026-12-04; texture is hidden on the site). For perturbed images the full-image answer is taken from
    # json/perturbation_model_recognition.json, and the windows are only run for models that recognised the full
    # image (a model that does not recognise the whole object gets an all-zero map).
    targets = []  # (oid, key, path, site image)
    for oid in ids:
        if not perturbations:
            targets.append((oid, "original", os.path.join(pr.DATA, oid, f"{oid}.png"), f"images/{oid}__original__0.jpg"))
            continue
        for p in ["deform", "add", "remove"]:
            for k in range(1, 6):
                f = os.path.join(pr.DATA, oid, p, f"{k}.png")
                if os.path.isfile(f):
                    targets.append((oid, f"{p}/{k}", f, f"images/{oid}__{p}__{k}.jpg"))
    recog = {}
    if perturbations:
        rr = json.load(open(pr.OUT))["sequences"]
        for key, ms in rr.items():
            oid, p = key.split("/")
            for m, v in ms.items():
                for k in range(1, 6):
                    recog[(oid, f"{p}/{k}", m)] = v["correct"][k]

    jobs = []
    for oid, key, path, _ in targets:
        img = Image.open(path).convert("RGB").resize((SIZE, SIZE))
        cells = [(r, c) for r, c, _ in (windows_for(img) if METHOD == "keep" else masks_for(img))]
        full = [] if perturbations else [(-1, -1)]
        for model in pr.MODELS:
            if perturbations and not recog.get((oid, key, model.split("/")[-1]), False):
                continue  # not recognised as a whole: no windows needed
            for r, c in full + cells:
                opts = bank[:]
                rng.shuffle(opts)
                jobs.append({"object": oid, "key": key, "model": model, "r": r, "c": c, "path": path, "options": opts})
    print(f"{len(targets)} images, {len(jobs)} calls ({len(pr.MODELS)} models)", flush=True)

    def variant(path: str, r: int, c: int) -> bytes:
        """Build the full image (r < 0) or one window / mask on the fly (keeps memory low on big runs)."""
        img = Image.open(path).convert("RGB").resize((SIZE, SIZE))
        if r < 0:
            return png_bytes(img)
        cell = SIZE / GRID
        n = KEEP if METHOD == "keep" else MASK
        y0, y1, x0, x1 = int(r * cell), int((r + n) * cell), int(c * cell), int((c + n) * cell)
        if METHOD == "keep":
            m = Image.new("RGB", img.size, (255, 255, 255))
            m.paste(img.crop((x0, y0, x1, y1)), (x0, y0))
        else:
            m = img.copy()
            m.paste((255, 255, 255), (x0, y0, x1, y1))
        return png_bytes(m)

    def run(j):
        n = pr.ask(j["model"], variant(j["path"], j["r"], j["c"]), j["options"])
        j["choice"] = j["options"][n - 1] if n else None
        j["correct"] = j["choice"] == SCENARIOS[j["object"]][0]
        return j

    with ThreadPoolExecutor(pr.WORKERS) as ex:
        done = list(ex.map(run, jobs))

    by = {}
    for j in done:
        by.setdefault((j["object"], j["key"], j["model"]), []).append(j)
    out = json.load(open(OUT)) if (perturbations and os.path.isfile(OUT)) else {"objects": {}}
    out.update({"method": METHOD, "grid": GRID, "mask": MASK, "keep": KEEP, "image_size": SIZE, "seed": SEED,
                "models": [m.split("/")[-1] for m in pr.MODELS]})
    for oid, key, path, site_img in targets:
        entry = {"image": site_img, "models": {}}
        for model in pr.MODELS:
            name = model.split("/")[-1]
            mine = by.get((oid, key, model), [])
            if perturbations:
                base_ok = recog.get((oid, key, name), False)
                rec = score_jobs(mine, oid, model) if base_ok else {"importance": [[0.0] * GRID for _ in range(GRID)],
                                                                    "masks": []}
                rec.update(baseline_correct=base_ok, baseline_choice=None)
            else:
                base = next(j for j in mine if j["r"] < 0)
                rec = score_jobs([j for j in mine if j["r"] >= 0], oid, model)
                rec.update(baseline_correct=base["correct"], baseline_choice=base["choice"])
            entry["models"][name] = rec
        obj = out["objects"].setdefault(oid, {"task": SCENARIOS[oid][0]})
        if key == "original":
            obj.update(task=SCENARIOS[oid][0], image=entry["image"], models=entry["models"])
        else:
            obj.setdefault("levels", {})[key] = entry
    json.dump(out, open(OUT, "w"), indent=1)
    if os.path.isdir(os.path.dirname(SITE)):
        shutil.copy(OUT, SITE)
    print(f"-> {OUT}" + (f" and {SITE}" if os.path.isdir(os.path.dirname(SITE)) else ""))
    for oid, key, _, _ in targets[:200]:
        ms = (out["objects"][oid]["models"] if key == "original" else out["objects"][oid]["levels"][key]["models"])
        print(f"  {oid:16s} {key:9s} " + "  ".join(
            f"{m.split('-')[0]}: " + (f"{sum(x['correct'] for x in v['masks'])}/{len(v['masks'])}"
                                      if v["baseline_correct"] else "not recognised") for m, v in ms.items()))


if __name__ == "__main__":
    main()

"""
Build the assets for the perturbation-recognition study (prolific-novel-concepts/perturbation-study/).

Takes every object in affordance-test/data/<id>/ that has all five perturbations at levels 1-5, and writes
  perturbation-study/images/<id>__<perturbation>__<level>.jpg   (level 0 = the original; 512 px JPEG)
  perturbation-study/stimuli.json   {"tasks": {id: task phrase} for all tasks, "stimuli": [{file, object, task,
                                     perturbation, level}, ...]}
The original is listed once (perturbation "original", level 0), so an object with all 25 levels gives 26 images.
Alternative sequences kept for comparison (2026-12-16), data/<id>/<perturbation>_variants/<name>/{1..5}.png, go to
  perturbation-study/images/variants/<id>__<perturbation>__<name>__<level>.jpg and variants.json
  [{object, perturbation, name, label, files: [level 1..5]}] (label from <name>/label.txt if present); the review
  page shows them next to the current sequence. They are not study stimuli.

Usage (from nvrd/affordance-test/): ../venv/bin/python3 code/study_assets/build_perturbation_study.py
"""
import json
import os
import sys
import time

from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # affordance-test
sys.path.insert(0, os.path.join(HERE, "code", "image_generation"))
from generate_affordance_guided import SCENARIOS  # noqa: E402

DATA = os.path.join(HERE, "data")
STUDY = os.path.join(os.path.dirname(os.path.dirname(HERE)), "prolific-novel-concepts", "perturbation-study")
PERTURBATIONS = ["deform", "add", "remove", "texture"]  # style dropped 2026-11-30
LEVELS = range(1, 6)
SIZE = 512


def save_jpg(src: str, dst: str):
    im = Image.open(src)
    if im.mode in ("RGBA", "LA"):  # flatten transparency onto white
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        im = bg
    im = im.convert("RGB")
    im.thumbnail((SIZE, SIZE))
    im.save(dst, "JPEG", quality=88)


def main():
    os.makedirs(os.path.join(STUDY, "images"), exist_ok=True)
    stimuli, skipped = [], []
    for oid in sorted(os.listdir(DATA)):
        base = os.path.join(DATA, oid, f"{oid}.png")
        levels = [os.path.join(DATA, oid, p, f"{k}.png") for p in PERTURBATIONS for k in LEVELS]
        if not os.path.isfile(base) or not all(os.path.isfile(f) for f in levels):
            skipped.append(oid)
            continue
        task = SCENARIOS[oid][0]
        items = [("original", 0, base)] + [(p, k, os.path.join(DATA, oid, p, f"{k}.png"))
                                            for p in PERTURBATIONS for k in LEVELS]
        for pert, lvl, src in items:
            name = f"{oid}__{pert}__{lvl}.jpg"
            save_jpg(src, os.path.join(STUDY, "images", name))
            stimuli.append({"file": f"images/{name}", "object": oid, "task": task, "perturbation": pert,
                            "level": lvl})
    variants = []
    os.makedirs(os.path.join(STUDY, "images", "variants"), exist_ok=True)
    for oid in sorted({s["object"] for s in stimuli}):
        for pert in PERTURBATIONS:
            vdir = os.path.join(DATA, oid, f"{pert}_variants")
            if not os.path.isdir(vdir):
                continue
            for vname in sorted(os.listdir(vdir)):
                srcs = [os.path.join(vdir, vname, f"{k}.png") for k in LEVELS]
                if not all(os.path.isfile(f) for f in srcs):
                    continue
                files = []
                for k, src in zip(LEVELS, srcs):
                    name = f"variants/{oid}__{pert}__{vname}__{k}.jpg"
                    save_jpg(src, os.path.join(STUDY, "images", name))
                    files.append(f"images/{name}")
                lab = os.path.join(vdir, vname, "label.txt")
                variants.append({"object": oid, "perturbation": pert, "name": vname, "files": files,
                                 "label": open(lab).read().strip() if os.path.isfile(lab) else vname})
    json.dump(variants, open(os.path.join(STUDY, "variants.json"), "w"), indent=2)
    # build stamp: the pages append ?v=<build> to image URLs, so a rebuilt image under the same file name is not served
    # from a stale browser cache (2026-12-16)
    out = {"tasks": {k: v[0] for k, v in SCENARIOS.items()}, "stimuli": stimuli, "build": time.strftime("%Y%m%d%H%M%S")}
    json.dump(out, open(os.path.join(STUDY, "stimuli.json"), "w"), indent=2)
    objs = sorted({s["object"] for s in stimuli})
    print(f"{len(variants)} variant sequences")
    print(f"{len(stimuli)} images from {len(objs)} objects -> {STUDY}  ({', '.join(objs)})")
    if skipped:
        print(f"skipped (missing original or some perturbation levels): {', '.join(skipped)}")


if __name__ == "__main__":
    main()

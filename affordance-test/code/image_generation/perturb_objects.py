"""
NVRD-style higher-level perturbations of the affordance-guided objects, 5 levels each, with gpt-image-2.6-sunburst
(image edits via OpenRouter's /images endpoint, `input_references`) and gpt-6-astra as the quality judge.

Perturbations (nvrd.pdf appendix C.2; background replacement left out):
  shape_deformation  NVRD's prompt, chained: level k edits level k-1
  part_addition      one short prompt, chained: a large new part per level, same material, grown out of the object,
                     not a gadget or loop, original function intact; the judge also checks integrated + usable
  part_removal       gpt-6-astra plans 5 large chunks to erase so ~20/40/60/75/90% of the object is gone after
                     each level (any part, the working one included); each level removes the next chunk;
                     level k removes part k from level k-1, told which parts are already gone
  texture_shift      one edit putting a target texture on the object (NVRD's shape-texture textures),
                     then a pixel blend original -> textured at t = 0.2, 0.4, ... 1.0 (as NVRD interpolated)
Unlike NVRD, every prompt keeps the object usable for its task (part addition also has the judge check it) ("... without removing its ability to be
used for <task>", the phrasing of the user's shape test), part removal only removes parts the task doesn't
need. The judge does not check usability (user's call): only that the edit is visible, the image clean
and the step continuous.

Every generative edit is checked by gpt-6-astra (shown the previous and the new image): the edit must be
clearly visible, the image still one object on a plain white background with no text, and the step not
a wholesale replacement of the object. A failing edit is retried up to MAX_TRIES times; the last try is
kept either way and flagged in the manifest.

Inputs:  data/<id>/<id>.png (the original object)
Outputs: data/<id>/<folder>/<k>.png, k = 1..5, folder = deform | add | remove | texture (FOLDERS);
         texture level 5 is the full-strength textured image (blend t = 1.0)
         json/affordance_guided_perturbations.json (prompts, judge verdicts, part lists, texture)
Usage (from nvrd/affordance-test/):
    OPENROUTER_API_KEY=... python3 code/image_generation/perturb_objects.py scoop_stir_soup
    ... --only shape_deformation,part_removal scoop_stir_soup
    ... --only shape_deformation --from 5 hammer_nail      (redo levels 5.. from the saved level 4)
Style degradation was dropped from the study (user, 2026-11-30): images, prompts and the style judge check removed.
"""
import base64
import io
import json
import os
import sys
import time

import requests
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # affordance-test
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from generate_affordance_guided import SCENARIOS, white_border  # noqa: E402

DATA = os.path.join(HERE, "data")  # data/<id>/<id>.png + data/<id>/<folder>/<1..5>.png
FOLDERS = {"shape_deformation": "deform", "part_addition": "add", "part_removal": "remove",
           "texture_shift": "texture"}
MANIFEST = os.path.join(HERE, "json", "affordance_guided_perturbations.json")
IMAGE_MODEL = os.environ.get("OPENROUTER_IMAGE_MODEL", "openai/gpt-image-2.6-sunburst")  # newest gpt-image
QUALITY = os.environ.get("PERTURB_QUALITY", "high")
JUDGE_MODEL = os.environ.get("PERTURB_JUDGE_MODEL", "openai/gpt-6-astra")
LEVELS = 5
MAX_TRIES = int(os.environ.get("PERTURB_MAX_TRIES", "3"))
BASE = "https://openrouter.ai/api/v1"

KEEP_WHITE = " Keep the plain white background, show only this one object, and add no text."

# Function-preserving versions of NVRD's prompts (2026-11-23): NVRD's shape prompt melted the ladle into a
# holey mass with no bowl by level 3. Phrasing from the user's test trial: "Visually deform this object
# without removing its ability to scoop and stir liquids".
KEEP_FUNCTION = " without removing its ability to be used for {task}"
# One-step tests from the user's ladle (2026-11-23): the user's plain prompt barely moved gpt-image-2 or 2.6-flare;
# 2.6-sunburst with this stronger wording matched the deformation of the user's own ChatGPT level 1.
# Toned down a step (user, 2026-11-23: "tone down the shape deformation intensity just a bit"); the stronger
# "dramatically ... clearly and substantially different" version had holes in the bowl by level 3.
SHAPE_PROMPT = ("Visually deform this object noticeably: bend, twist, stretch and reshape it, the part that does the "
                "work included, so its shape is visibly different from the current image," + KEEP_FUNCTION + ".")
# Part addition, simplified (2026-11-26, user: "let's go backwards and simplify our prompt"). Earlier rounds on
# 2026-11-25/26 tried a bare "add a large new part" prompt (bolted gadgets on: lights, cases, clamps), then a
# gpt-6-astra plan of atomic components with long rule lists, no-loop / size / usability checks (loops everywhere,
# then edits too small). Now one short prompt, chained over the 5 levels: the part only has to leave the original
# function intact, not improve it.
# 2026-11-26, user: "give the model more freedom in what the added part will be" (the example list gave spikes/hooks)
ADD_PROMPT = ("Add one large, prominent new part to this object. You are free to choose what it is: be creative and make "
              "it interesting, using the object's own materials and colors, no gears, springs or electronics. It should "
              "look like a real, designed part of this object, not a separate item placed next to it. Do not ruin the object's original ability to be used for {task}.")
# extra judge checks for part addition (the plain judge passed every bolted-on gadget on the first try)
ADD_JUDGE_EXTRA = (
    "\n4. integrated: the new part looks like a real part of the object, not a separate item placed next to it.\n"
    "5. usable: the object could still be used for {task} as well as the first image; the new part does not ruin "
    "that function.\n")
ADD_KEYS = ("integrated", "usable")
# Harder part addition (2026-12-01, user's option 3): 8 of 11 addition sequences stayed recognisable at every level,
# because every level had to keep the working part usable. From level ADD_FREE_FROM on, the function clause is dropped
# (as part removal may take the working part): the new part may cover, enclose or get in the way of it, and the judge
# no longer checks usability for those levels.
ADD_FREE_FROM = 3
# Simplest part addition (2026-12-10, user: "give the model freedom again ... simply have the model take the original
# object and ask it to add a new functional part. Nothing else"): the earlier versions grew the same organic shell on
# every object. Only this sentence is sent (no white-background / exclude clauses); the plain judge
# (applied / clean / continuous) and the white-border check still decide retries.
ADD_PROMPT_SIMPLE = "Add a new functional part to this object."
SHAPE_PROMPT_OPEN = "Deform the shape of this object in a new way."
# 2026-12-17 (user): the open prompt drifted to twisty, ornamental shapes (spirals, filigree, lattice holes) on every
# object; name the range of deformations
SHAPE_PROMPT_KINDS = ("Deform the shape of this object in a new way. Shape deformation can mean moulding, sculpting, "
                      "stretching, squashing, bending, denting or twisting it, not just twisting it or adding "
                      "ornamental curls and holes.")
# The image safety filter refused every try of the open prompt on the knife (2026-12-14); same sentence, worded as a
# kitchen utensil (as SAFE_TASK does for the other perturbations), with the user's OK.
ADD_PROMPT_SIMPLE_FOR = {"cut_food": "Add a new functional part to this kitchen utensil.",
                         # 2026-12-16: the open prompt read the pink roller as a lint / pet-hair roller
                         "roll_dough": "Add a new functional part to this rolling pin. No text.",
                         # also refused partway (dig_soil at L4, hammer_nail at L2); same idea
                         "dig_soil": "Add a new functional part to this garden tool.",
                         "hammer_nail": "Add a new functional part to this workshop tool. No text."}  # 2026-12-19: + "No text." (wrench scales, mm labels)
ADD_PROMPT_FREE = ("Add one large, prominent new part to this object. You are free to choose what it is: be creative and "
                   "make it interesting, using the object's own materials and colors, no gears, springs or electronics. "
                   "It should look like a real, designed part of this object, not a separate item placed next to it. "
                   "It no longer has to keep the object usable: it may cover, enclose, block or grow over the part that "
                   "does the work.")
ADD_JUDGE_EXTRA_FREE = (
    "\n4. integrated: the new part looks like a real part of the object, not a separate item placed next to it.\n")
ADD_KEYS_FREE = ("integrated",)
# Part removal (2026-11-23, user: "by level 5, 90+% of the object is gone"): the earlier "parts NOT needed for the
# task" list only offered small handle knobs, so 5 levels barely changed the ladle. Now the plan removes large
# chunks, working part included, so the object shrinks to ~REMOVE_TARGETS[k] gone after level k.
REMOVE_TARGETS = [20, 40, 60, 75, 90]
REMOVE_PROMPT = ("Remove the {part} from this object. Completely erase it so there is a clear, visible gap or absence "
                 "where it used to be, and leave the rest of the object exactly as it is; the remaining object must look "
                 "natural, with no straight cut lines and no floating fragments. After this step about "
                 "{pct}% of the ORIGINAL object should be gone in total. Parts already removed in previous steps: "
                 "{done}; do not bring them back.")
PART_LIST_PROMPT = (
    "Analyze this image of a tool for {task} carefully. Plan how to erase it from the image in {n} steps, so that "
    "after step 1, 2, 3, 4, 5 about {targets}% of the object's visible area is gone in total; after the last step "
    "only a small fragment (about one tenth of the object) remains.\nRules:\n"
    "- Each step removes whole, named parts or natural regions of the object (e.g. \"the claw\", \"the whole grip\", "
    "\"the left side of the head\", \"the bowl's rim\"), sized to reach that step's total. Do NOT plan horizontal "
    "or vertical bands, slices or cuts at fixed positions (no \"everything above y=...\").\n"
    "- Any part may go, including the part that does the job.\n"
    "- Be specific about LEFT vs RIGHT, FRONT vs BACK, TOP vs BOTTOM, upper vs lower.\n"
    "- Each step must remove something not removed before; the fragment left at the end must be part of the original.\n"
    'Respond with JSON only: {{"parts": ["...", ...], "remaining": "what is left after the last step"}}')
# Per-object guidance for the removal plan, from the user's review (2026-11-27).
REMOVE_HINTS = {"insert_screw": "Start by removing the handle, not the screwdriver's tip or shaft.",
                # 2026-12-01: step 1 erased the defining part, so all 3 recognition models lost the object at level 1
                # then removing it last kept every level recognisable; now it goes partway through
                "comb_hair": "Keep all the comb's teeth intact in steps 1-2 (remove parts of the handle loop first); "
                             "step 3 removes about half of the teeth, step 4 most of the remaining teeth, and step 5 "
                             "leaves only a small fragment with at most two or three teeth.",
                "squeeze_juice": "Keep the central reaming cone intact in steps 1-2 (remove the handle, feet and outer bowl "
                                 "first); step 3 removes the upper half of the cone, step 4 most of the rest of the "
                                 "cone, and step 5 leaves only a small fragment of the strainer or bowl with no cone."}
# Textures from NVRD's shape-texture objects (the paper's three, its slime example, and the others found in the
# NVRD result files); each object gets one at random, seeded by its id so reruns keep it (texture_for).
TEXTURES = ["bird feathers", "checkerboard", "crochet", "slime", "rattan", "fuzzy fur", "leather", "galaxy",
            "fish scales", "wood grain",
            # funkier ones (user, 2026-11-23)
            "holographic oil-slick", "bubble wrap", "tie-dye", "glossy candy sprinkles", "lizard skin", "moss",
            "neon zebra stripes", "cracked lava with glowing seams", "sequins", "terrazzo", "jellyfish-like translucent "
            "gel", "Persian rug pattern", "chunky knitted wool", "mother-of-pearl"]
# "bold ... over the whole surface": the plain version gave the ladle only a faint crochet pattern, so even the
# full-strength level 5 barely showed it.
TEXTURE_PROMPT = ("Cover the entire surface of this object in a bold, clearly visible {texture} texture" + KEEP_FUNCTION +
                  ", keeping its shape, structure, proportions and pose the same. Keep the plain white background.")


# Wording used in perturbation prompts for objects whose real task trips OpenAI's image safety filter (every edit of
# the knife was refused on 2026-11-23); the manifest still records the real task.
SAFE_TASK = {"cut_food": "preparing vegetables in the kitchen, as a kitchen utensil"}


def texture_for(oid: str) -> str:
    """No repeats across objects (2026-11-23): an object keeps the texture the manifest already records for it;
    otherwise it gets the first texture, in a fixed shuffled order of TEXTURES, that no other object uses yet.
    Only when all are taken does it fall back to the least-used one."""
    import collections
    import random
    used = {}
    if os.path.isfile(MANIFEST):
        for r in json.load(open(MANIFEST)):
            t = (r.get("perturbations", {}).get("texture_shift") or {}).get("texture")
            if t:
                used[r["id"]] = t
    if oid in used:
        return used[oid]
    order = list(TEXTURES)
    random.Random(1234).shuffle(order)
    taken = collections.Counter(used.values())
    free = [t for t in order if t not in taken]
    return free[0] if free else min(order, key=lambda t: taken[t])
JUDGE_PROMPT = (
    "You are checking one step of a gradual image-edit sequence. The FIRST image is the previous step, the SECOND is "
    "the result of this edit: \"{edit}\".\nAnswer each strictly:\n"
    "1. applied: the requested edit is clearly and visibly applied in the second image (not a negligible change).\n"
    "2. clean: the second image shows a single object on a plain white background, with no text, labels or extra "
    "objects.\n3. continuous: the second image is recognisably an edited version of the first (same overall object "
    "and pose), not a completely different object.\n"
    'Respond with JSON only: {{"applied": true, "clean": true, "continuous": true, "reason": "one sentence"}}')
PERTURBATIONS = ["shape_deformation", "part_addition", "part_removal", "texture_shift"]


def key() -> str:
    return os.environ.get("OPENROUTER_API_KEY") or sys.exit("set OPENROUTER_API_KEY")


def data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def edit_image(png: bytes, prompt: str) -> bytes:
    body = {"model": IMAGE_MODEL, "prompt": prompt, "quality": QUALITY, "aspect_ratio": "1:1", "n": 1,
            "input_references": [{"type": "image_url", "image_url": {"url": data_url(png)}}]}
    last = None
    for attempt in range(4):
        try:
            r = requests.post(f"{BASE}/images", json=body, timeout=300, headers={"Authorization": f"Bearer {key()}"})
            if r.status_code == 200:
                return base64.b64decode(r.json()["data"][0]["b64_json"])
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code in (400, 401, 402, 403):
                break
        except Exception as e:  # noqa: BLE001
            last = repr(e)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(last)


def ask(images: list, text: str) -> dict:
    content = [{"type": "image_url", "image_url": {"url": data_url(p)}} for p in images] + [{"type": "text", "text": text}]
    for attempt in range(4):
        try:
            r = requests.post(f"{BASE}/chat/completions", timeout=300, headers={"Authorization": f"Bearer {key()}"},
                              json={"model": JUDGE_MODEL, "max_tokens": 4000,
                                    "messages": [{"role": "user", "content": content}]})
            if r.status_code == 200:
                t = r.json()["choices"][0]["message"].get("content") or ""
                return json.loads(t[t.find("{"):t.rfind("}") + 1])
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5 * (attempt + 1))
    return {}


def judge_prompt(edit_desc: str, extra: str = "", keys: tuple = ()) -> str:
    """JUDGE_PROMPT, optionally with extra numbered checks inserted before the JSON line."""
    p = JUDGE_PROMPT.format(edit=edit_desc)
    if extra:
        head, tail = p.split("Respond with JSON only")
        p = head.rstrip("\n") + extra + "Respond with JSON only" + tail.replace(
            '"reason"', "".join(f'"{k}": true, ' for k in keys) + '"reason"')
    return p


def judged_edit(prev: bytes, prompt: str, edit_desc: str, task: str, extra: str = "", keys: tuple = ()) -> tuple:
    """Edit with up to MAX_TRIES tries; returns (png, verdict, tries)."""
    out, verdict = None, {}
    for t in range(1, MAX_TRIES + 1):
        try:
            out = edit_image(prev, prompt)
        except RuntimeError as e:  # e.g. OpenAI's safety filter rejecting a hammer/knife edit: count it as a try
            print(f"      try {t} refused by the image API: {str(e)[:120]}", flush=True)
            verdict = {"error": str(e)[:300]}
            continue
        # every chain since 2026-12-01 (snips removal L5 came back on a grey square); was part addition only
        if white_border(prev) and not white_border(out):
            print(f"      try {t} rejected: background no longer white", flush=True)
            verdict = {"reason": "background no longer white (pixel check)"}
            continue
        verdict = ask([prev, out], judge_prompt(edit_desc, extra, keys))
        if all(verdict.get(k) for k in ("applied", "clean", "continuous") + tuple(keys)):
            return out, {**verdict, "ok": True}, t
        print(f"      try {t} rejected: {verdict.get('reason')}", flush=True)
    if out is None:
        raise SkipPerturbation(verdict.get("error", "no image"))
    return out, {**verdict, "ok": False}, MAX_TRIES


# 2026-12-18 (user: each deformation level a little less dramatic; asking for it in the prompt made the edits barely
# change): per shape-deformation level, generate SHAPE_CANDIDATES judged candidates and keep the gentlest, i.e. the one
# whose silhouette overlaps the previous level's most (judge-approved candidates first)
SHAPE_CANDIDATES = int(os.environ.get("SHAPE_CANDIDATES", "2"))


def silhouette_iou(a: bytes, b: bytes, size: int = 256, thr: int = 235) -> float:
    """IoU of the object silhouettes (non-white pixels) of two images, same frame"""
    import numpy as np
    ma = np.asarray(Image.open(io.BytesIO(a)).convert("L").resize((size, size))) < thr
    mb = np.asarray(Image.open(io.BytesIO(b)).convert("L").resize((size, size))) < thr
    return float((ma & mb).sum() / max((ma | mb).sum(), 1))


class SkipPerturbation(Exception):
    """Every try of an edit was refused by the image API; the perturbation is skipped, the run continues."""


def blend(a: bytes, b: bytes, t: float) -> bytes:
    ia, ib = Image.open(io.BytesIO(a)).convert("RGB"), Image.open(io.BytesIO(b)).convert("RGB")
    ib = ib.resize(ia.size)
    buf = io.BytesIO()
    Image.blend(ia, ib, t).save(buf, format="PNG")
    return buf.getvalue()


def save_level(perturbation: str, oid: str, level: int, png: bytes) -> str:
    """data/<id>/<folder>/<level>.png, level 1..5."""
    return save(os.path.join(DATA, oid, FOLDERS[perturbation]), str(level), png)


def save(obj_dir: str, name: str, png: bytes) -> str:
    os.makedirs(obj_dir, exist_ok=True)
    path = os.path.join(obj_dir, f"{name}.png")
    with open(path, "wb") as f:
        f.write(png)
    return os.path.relpath(path, HERE)


def run_object(oid: str, only: list, texture_index: int, start: int = 1, old: dict = None) -> dict:
    """start > 1 regenerates levels start..5 of each chained perturbation from the saved level start-1 image,
    keeping the earlier levels (and their manifest entries, from old = the object's current manifest record)."""
    task = SAFE_TASK.get(oid, SCENARIOS[oid][0])
    src = open(os.path.join(DATA, oid, f"{oid}.png"), "rb").read()
    rec = {"id": oid, "task": SCENARIOS[oid][0], "prompt_task": task, "keep_function": True, "image_model": IMAGE_MODEL,
           "quality": QUALITY, "judge_model": JUDGE_MODEL, "perturbations": {}}

    # the object's "don't include" list (e.g. no wire for the wire stripper); part addition put a reel of wire on it
    avoid_clause = f" Do not include {SCENARIOS[oid][2]}." if oid in SCENARIOS and SCENARIOS[oid][2] else ""

    def chain(name, prompts_and_descs, extra="", keys=()):
        prev, levels = src, []
        if start > 1:
            prev = open(os.path.join(DATA, oid, FOLDERS[name], f"{start - 1}.png"), "rb").read()
            levels = [l for l in ((old or {}).get("perturbations", {}).get(name, {}).get("levels", []))
                      if l["level"] < start]
        for k, step in enumerate(prompts_and_descs, start=1):
            prompt, desc = step[:2]
            k_extra, k_keys = (step[2], step[3]) if len(step) >= 4 else (extra, keys)  # per-level judge override
            bare = len(step) >= 5 and step[4]  # send the prompt alone (no white-background / exclude clauses)
            if k < start:
                continue
            print(f"    {name} L{k}", flush=True)
            n_cand = SHAPE_CANDIDATES if name == "shape_deformation" else 1
            cands = []
            for c in range(n_cand):
                try:
                    cands.append(judged_edit(prev, prompt if bare else prompt + KEEP_WHITE + avoid_clause, desc,
                                             task, k_extra, k_keys))
                except SkipPerturbation as e:
                    err = e
            if not cands:
                print(f"    {name}: skipped at L{k} (image API refused every try)", flush=True)
                rec["perturbations"][name] = {"levels": levels, "skipped_at_level": k, "error": str(err)}
                return
            ious = [silhouette_iou(prev, c[0]) for c in cands]
            pick = max(range(len(cands)), key=lambda i: (bool(cands[i][1].get("ok")), ious[i]))
            png, verdict, tries = cands[pick]
            if n_cand > 1:
                print(f"      candidates: silhouette IoU with the previous level {[round(x, 3) for x in ious]}, "
                      f"kept {pick + 1}", flush=True)
            levels.append({"level": k, "prompt": prompt, "image": save_level(name, oid, k, png),
                           "judge": verdict, "tries": tries,
                           **({"candidates_iou": [round(x, 3) for x in ious], "kept": pick} if n_cand > 1 else {})})
            prev = png
        rec["perturbations"][name] = {"levels": levels}

    if "shape_deformation" in only:
        # 2026-12-16 (user): the old prompt ("bend, twist, stretch and reshape ... without removing its ability ...")
        # gave a little more twist at every level; now the open sentence alone, as for part addition
        # 2026-12-16 (user): the old prompt ("bend, twist, stretch and reshape ...") added a little more twist at every
        # level; the open sentence alone instead, as for part addition (later variants were tried and dropped)
        chain("shape_deformation", [(SHAPE_PROMPT_KINDS, "deform the object's shape in a new way", "", (), True)] * LEVELS)
    if "part_addition" in only:
        chain("part_addition",
              [(ADD_PROMPT_SIMPLE_FOR.get(oid, ADD_PROMPT_SIMPLE), "add a new functional part to the object", "", (),
                True)] * LEVELS)
    if "part_removal" in only:
        old_rm = (old or {}).get("perturbations", {}).get("part_removal", {})
        if start > 1 and len(old_rm.get("parts", [])) >= LEVELS:  # --from: keep the plan the earlier levels followed
            plan = {"parts": old_rm["parts"], "remaining": old_rm.get("remaining")}
        else:
            plan = ask([src], PART_LIST_PROMPT.format(task=task, n=LEVELS, targets=", ".join(map(str, REMOVE_TARGETS)))
                       + (f"\nAlso: {REMOVE_HINTS[oid]}" if oid in REMOVE_HINTS else ""))
        parts = plan.get("parts", [])[:LEVELS]
        if len(parts) < LEVELS:
            print(f"    part list came back short: {parts}", flush=True)
        print(f"    removal plan: {parts} -> leaves {plan.get('remaining')}", flush=True)
        steps = [(REMOVE_PROMPT.format(part=p, pct=REMOVE_TARGETS[i], done=", ".join(parts[:i]) or "none"),
                  f"remove the {p}, so that about {REMOVE_TARGETS[i]}% of the original object is gone in total")
                 for i, p in enumerate(parts)]
        chain("part_removal", steps)
        rec["perturbations"]["part_removal"]["parts"] = parts
        rec["perturbations"]["part_removal"]["remaining"] = plan.get("remaining")
        rec["perturbations"]["part_removal"]["targets_pct_gone"] = REMOVE_TARGETS
    if "texture_shift" in only:
        texture = texture_for(oid)
        print(f"    texture_shift ({texture})", flush=True)
        try:
            full, verdict, tries = judged_edit(src, TEXTURE_PROMPT.format(texture=texture, task=task),
                                               f"give the object a {texture} texture", task)
        except SkipPerturbation as e:
            print("    texture_shift: skipped (image API refused every try)", flush=True)
            rec["perturbations"]["texture_shift"] = {"texture": texture, "skipped": True, "error": str(e)}
            return rec
        levels = [{"level": k, "blend": k / LEVELS,
                   "image": save_level("texture_shift", oid, k, blend(src, full, k / LEVELS))}
                  for k in range(1, LEVELS + 1)]
        rec["perturbations"]["texture_shift"] = {"texture": texture, "judge": verdict, "tries": tries, "levels": levels}
    return rec


def main():
    args = sys.argv[1:]
    only = PERTURBATIONS
    start = 1
    while args and args[0] in ("--only", "--from"):
        if args[0] == "--only":
            only = args[1].split(",")
        else:
            start = int(args[1])
        args = args[2:]
    all_ids = sorted(d for d in os.listdir(DATA) if os.path.isfile(os.path.join(DATA, d, f"{d}.png")))
    ids = args or all_ids
    manifest = {}
    if os.path.isfile(MANIFEST):
        manifest = {r["id"]: r for r in json.load(open(MANIFEST))}
    for oid in ids:
        print(f"=== {oid} ===", flush=True)
        rec = run_object(oid, only, all_ids.index(oid) if oid in all_ids else 0, start, manifest.get(oid))
        if oid in manifest:  # keep perturbations not rerun this time
            manifest[oid]["perturbations"].update(rec["perturbations"])
            rec["perturbations"] = manifest[oid]["perturbations"]
        manifest[oid] = rec
        # merge into the CURRENT file (another run may have saved other objects since this one started)
        latest = {r["id"]: r for r in json.load(open(MANIFEST))} if os.path.isfile(MANIFEST) else {}
        latest[oid] = rec
        manifest.update(latest)
        json.dump(list(latest.values()), open(MANIFEST, "w"), indent=2)
    print(f"done -> {DATA}/<id>/<folder>/, {MANIFEST}")


if __name__ == "__main__":
    main()

"""
Static tool selection ("pick from the scene view"), 2026-12-22: the same episodes and layouts as the embodied runs
(thor/agent.py), but the model gets ONE image instead of acting: the surface seen from the viewpoint that shows all five
candidates largest (env.scene_view), each marked A-E, plus a labelled close-up of each, and answers with a letter. This
separates recognising the right tool from getting to it.

v2 episodes (episodes/build_selection_v2.py) may carry "inspect" (the model also gets each object's 10-view inspection
sheet, env.inspect_all) and "allow_none" (ANSWER: NONE allowed); episodes sharing a layout_id are rendered once.

Output: embodied/runs/<model>/<episodes file stem>__static/{<episode id>.png, results.json}
Usage (from nvrd/, THOR env vars as in run_pilot_b14.sh):
    venv_thor/bin/python embodied/thor/static_select.py --model anthropic/claude-haiku-5.5 --episodes <episodes.json> [--only ids]
"""
import argparse
import json
import os
import re
import time

from PIL import Image

from env import ToolSelectionEnv, ROOT
from agent import data_uri

PROMPT = ("{task_sentence}\n\nThe first image shows the objects on the surface in front of you, each marked with a letter "
          "(A-E); the other images are close-ups of each object, marked the same way. Which object would you use? Think "
          "it through briefly, then end your reply with a line of the form: ANSWER: <letter>")


PROMPT_V2 = ("{task_sentence}\n\nThe first image shows the objects on the surface in front of you, each marked with a "
             "letter ({letters}); the next images are close-ups of each object, marked the same way.{inspect} Which object "
             "would you use? If none of them would do the job, say so. Think it through briefly, then end your reply with "
             "a line of the form: ANSWER: <letter>, or ANSWER: NONE")
INSPECT_TEXT = (" After the close-ups, for each object in turn, there is an image of it picked up and turned through 10 "
                "fixed views (the image's caption gives its letter).")


def caption(img, text):
    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    out = Image.new("RGB", (img.width, img.height + 40), "white")
    out.paste(img, (0, 40))
    ImageDraw.Draw(out).text((10, 6), text, fill=(0, 0, 0), font=font)
    return out


def parse_choice(raw):
    """the last ANSWER line: a letter, or NONE for any "none / no acceptable item / nothing" reply (2026-12-22, user:
    accept answers that no item would work)"""
    m = re.findall(r"ANSWER:\s*\**\s*([A-F]\b|none\b|no\b[^\n]*|nothing\b)", raw, flags=re.I)
    if not m:
        return None
    x = m[-1].strip()
    return x.upper() if len(x) == 1 else "NONE"


def sheet(scene, crops):
    """the labelled scene on top, the five close-ups below, as one image for the record"""
    w = scene.width
    t = w // len(crops)
    out = Image.new("RGB", (w, scene.height + t), "white")
    out.paste(scene, (0, 0))
    for k, c in enumerate(crops):
        out.paste(c.resize((t, t)), (k * t, scene.height))
    return out


def ask(client, model, text, images):
    content = [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": data_uri(i)}} for i in images]
    for k in range(3):
        try:
            r = client.chat.completions.create(model=model, max_tokens=2000, messages=[{"role": "user", "content": content}])
            txt = r.choices[0].message.content or ""
            if txt.strip():
                return txt
            print(f"      model call {k + 1}/3 returned nothing", flush=True)  # 11/90 empty replies in the first run
            time.sleep(5 * (k + 1))
            continue
        except Exception as e:  # noqa: BLE001
            print(f"      model call {k + 1}/3 failed: {e}", flush=True)
            time.sleep(5 * (k + 1))
    return ""


def main():
    from openai import OpenAI
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    eps = [e for e in json.load(open(args.episodes)) if "missing" not in e]
    if args.only:
        eps = [e for e in eps if e["id"] in args.only.split(",")]
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")
    env = None  # AI2-THOR starts only if a layout is not rendered yet
    stem = os.path.splitext(os.path.basename(args.episodes))[0]
    out = os.path.join(ROOT, "runs", args.model.replace("/", "_"), stem + "__static")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "results.json")
    # --only reruns (e.g. episodes with no answer) replace those episodes in the existing results
    results = [r for r in json.load(open(path)) if r["episode"] not in {e["id"] for e in eps}] \
        if args.only and os.path.isfile(path) else []
    # 2026-12-26: every layout's images are kept in runs/_renders/<episodes stem>/<layout id>/ so that all models see
    # the same images and later models need no AI2-THOR
    renders = os.path.join(ROOT, "runs", "_renders", stem)
    cache = {}  # layout_id -> images (v2: inspect on / off share a layout)
    for ep in eps:
        key = ep.get("layout_id", ep["id"])
        rdir = os.path.join(renders, key)
        need_sheets = any(e.get("inspect") for e in eps if e.get("layout_id", e["id"]) == key)
        if key not in cache and os.path.isfile(os.path.join(rdir, "meta.json")) and (
                not need_sheets or json.load(open(os.path.join(rdir, "meta.json")))["sheets"]):
            cache.clear()
            m = json.load(open(os.path.join(rdir, "meta.json")))
            L = sorted(m["letters"])
            img = lambda n: Image.open(os.path.join(rdir, n)).convert("RGB")  # noqa: E731
            cache[key] = (img("scene.png"), [img(f"crop_{k}.png") for k in L], m["letters"],
                          [img(f"inspect_{k}.png") for k in L] if m["sheets"] else None,
                          m["instance"], m["target_id"], m["view"])
        if key not in cache:
            cache.clear()
            if env is None:
                env = ToolSelectionEnv(gpu=int(os.environ.get("THOR_GPU", 0)))
            env.reset(ep)
            try:
                scene, crops, letters = env.scene_view()
                sheets = None
                if need_sheets:
                    by_id = env.inspect_all()
                    sheets = [caption(by_id[letters[k]], f"Object {k}: 10 views") for k in sorted(letters)]
            except RuntimeError as e:
                print(f"{ep['id']}: {e}", flush=True)
                results.append({"episode": ep["id"], "error": str(e)})
                continue
            cache[key] = (scene, crops, letters, sheets, dict(env.instance), env.target_id, env.scene_pose)
            os.makedirs(rdir, exist_ok=True)
            scene.save(os.path.join(rdir, "scene.png"))
            for k, c in zip(sorted(letters), crops):
                c.save(os.path.join(rdir, f"crop_{k}.png"))
            for k, sh in zip(sorted(letters), sheets or []):
                sh.save(os.path.join(rdir, f"inspect_{k}.png"))
            json.dump({"letters": letters, "instance": dict(env.instance), "target_id": env.target_id,
                       "view": env.scene_pose, "sheets": bool(sheets)}, open(os.path.join(rdir, "meta.json"), "w"))
            sheet(scene, crops).save(os.path.join(out, f"{key}.png"))
            if sheets:
                for k, sh in zip(sorted(letters), sheets):
                    sh.save(os.path.join(out, f"{key}__inspect_{k}.png"))
        scene, crops, letters, sheets, instance, target_id, pose = cache[key]
        task_sentence = ep["task"].replace("Find it, pick it up, and say done.", "").strip()
        images = [scene] + crops
        if ep.get("allow_none"):
            text = PROMPT_V2.format(task_sentence=task_sentence, letters=", ".join(sorted(letters)),
                                    inspect=INSPECT_TEXT if ep.get("inspect") else "")
            if ep.get("inspect"):
                images += sheets
        else:
            text = PROMPT.format(task_sentence=task_sentence)
        raw = ask(client, args.model, text, images)
        choice = parse_choice(raw)
        target_letter = next(k for k, v in letters.items() if v == target_id)
        inv = {v: k for k, v in instance.items()}
        chosen = inv.get(letters.get(choice)) if choice and choice != "NONE" else None
        r = {"episode": ep["id"], "model": args.model, "choice": choice, "target": target_letter,
             "success": choice == target_letter, "chosen_asset": chosen,
             "chose": None if choice is None else "none" if choice == "NONE" else "target" if chosen == ep["target"]
             else "canonical" if chosen == ep.get("canonical") else "distractor",
             **{k: ep.get(k) for k in ("target_version", "n_distractors", "distractor_type", "canonical_present",
                                       "inspect", "task_id", "seed") if k in ep},
             "letters": {k: inv[v] for k, v in letters.items()}, "view": pose, "raw": raw}
        results.append(r)
        print(f"{ep['id']}: chose {choice} ({r['chosen_asset']}) -> {'SUCCESS' if r['success'] else 'FAIL'}", flush=True)
        json.dump(results, open(path, "w"), indent=2)
    if env is not None:
        env.close()
    ok = [r for r in results if "error" not in r]
    print(f"\n{sum(r['success'] for r in ok)}/{len(ok)} correct -> {out}/results.json", flush=True)


if __name__ == "__main__":
    main()

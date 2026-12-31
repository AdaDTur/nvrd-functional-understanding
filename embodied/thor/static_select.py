"""
Static tool selection ("pick from the scene view"), 2026-12-22: the same episodes and layouts as the embodied runs
(thor/agent.py), but the model gets ONE image instead of acting: the surface seen from the viewpoint that shows all five
candidates largest (env.scene_view), each marked A-E, plus a labelled close-up of each, and answers with a letter. This
separates recognising the right tool from getting to it.

v2 episodes (episodes/build_selection_v2.py) carry "allow_none" (ANSWER: NONE allowed) and inspection levels (2026-12-29):
"inspect_obj" / "inspect_part" = none / optional / forced ("inspect": True on older episodes = object forced). Forced:
the sheets come with the question (object: 10 views, env.inspect; parts: env.inspect_parts). Optional: the model may
ask for them (INSPECT / PARTS / PART lines) for up to MAX_ROUNDS rounds before answering. Episodes sharing a layout_id
share one rendering, kept in runs/_renders/<episodes stem>/<layout id>/ for every model.
Two passes (2026-12-29): --render_only (one AI2-THOR process) renders every layout with all its sheets; model passes
with --no_render (no GPU) wait for each layout and can run side by side.

Output: embodied/runs/<model>/<episodes file stem>__static/{<episode id>.png, results.json}
Usage (from nvrd/, THOR env vars as in run_pilot_b14.sh):
    venv_thor/bin/python embodied/thor/static_select.py --render_only --episodes <episodes.json>
    venv_thor/bin/python embodied/thor/static_select.py --model anthropic/claude-haiku-5.5 --episodes <episodes.json> \
        --no_render --skip_done [--only ids]
"""
import argparse
import json
import os
import re
import time

from PIL import Image

from env import ToolSelectionEnv, ROOT  # noqa: E402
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


FORCED_PART_TEXT = (" Then, for each object in turn, there is an image of its parts (the caption gives its letter): the top "
                    "row shows the object with each part in its own colour, the second row shows the parts pulled apart "
                    "and labelled with their numbers, and each row below shows one part on its own (its number and "
                    "colour on the left); in those rows the columns are views turned 0, 90, 180 and 270 degrees and from "
                    "the top.")
OPTIONAL_TEXT = (" Before answering, you may look more closely: reply with one or more of these lines and you will get "
                 "the images: {opts}. Ask for as many as you like at once, and ask again after seeing them if you want "
                 "(up to {rounds} times). When you are ready, answer.")
OPT_OBJ = "INSPECT: <letter> (the object picked up and turned through 10 fixed views)"
OPT_PART = ("PARTS: <letter> (how the object is made up of parts: each part in its own colour, the parts pulled apart and "
            "numbered, and each part on its own, from 5 views), PART: <letter> <number> (one part on its own, turned through 10 fixed views)")
MAX_ROUNDS = 5
MAX_TOKENS = 2000  # per reply; --max_tokens (2026-12-31: 8000, open models think at length and were cut off at 2000)
REQ = re.compile(r"^\W*(INSPECT|PARTS|PART)\W*:?\W*([A-F])\b(?:\W+(\d+))?", re.I | re.M)
# 2026-12-31: some models (GLM-5.4) write requests inline, several letters at once: "... closely. PARTS: A B", "PART: A 1"
REQ_INLINE = re.compile(r"(?<![A-Za-z])(INSPECT|PARTS|PART):\s*([A-F](?:(?:\s*,\s*|\s+and\s+|\s+)[A-F]\b)*)(?:\s+(\d+))?")


def requests_in(text):
    """[(kind, letter, number or "")] from request lines (REQ) and uppercase inline requests (REQ_INLINE)"""
    out = REQ.findall(text or "")
    for kind, letters, num in REQ_INLINE.findall(text or ""):
        ls = re.findall(r"[A-F]", letters)
        out += [(kind, ls[0], num)] if kind == "PART" and num else [(kind, l_, "") for l_ in ls]
    return out


def levels(ep):
    """(object, part) inspection level: none / optional / forced (episodes before 2026-12-29: "inspect" = forced)"""
    return (ep.get("inspect_obj") or ("forced" if ep.get("inspect") else "none"), ep.get("inspect_part", "none"))


def ask(client, model, text, images, history=None):
    """one model turn; history = earlier [user, assistant, ...] messages of an optional-inspection conversation"""
    content = [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": data_uri(i)}} for i in images]
    messages = (history or []) + [{"role": "user", "content": content}]
    for k in range(6):  # 2026-12-31: 6 tries (parallel workers can hit rate limits)
        try:
            r = client.chat.completions.create(model=model, max_tokens=MAX_TOKENS, messages=messages)
            txt = r.choices[0].message.content or ""
            if txt.strip():
                return txt
            print(f"      model call {k + 1}/6 returned nothing", flush=True)  # 11/90 empty replies in the first run
            time.sleep(5 * (k + 1))
            continue
        except Exception as e:  # noqa: BLE001
            print(f"      model call {k + 1}/6 failed: {e}", flush=True)
            time.sleep(10 * (k + 1))
    return ""


class Layout:
    """one rendered layout in runs/_renders/<episodes stem>/<layout id>/ (2026-12-29: also the part sheets)"""

    def __init__(self, rdir):
        self.dir = rdir
        self.meta = json.load(open(os.path.join(rdir, "meta.json")))
        self.letters = self.meta["letters"]

    def img(self, name):
        return Image.open(os.path.join(self.dir, name)).convert("RGB")

    def complete(self, need_parts=True):
        return bool(self.meta.get("sheets")) and (not need_parts or "parts" in self.meta)

    def scene_and_crops(self):
        return [self.img("scene.png")] + [self.img(f"crop_{k}.png") for k in sorted(self.letters)]

    def n_parts(self, letter):
        return self.meta["parts"].get(letter, 0)


def render_layout(env, ep, rdir, out=None, parts=True):
    """scene, close-ups, and for every object: its 10-view sheet, and (parts) its parts sheet and each part's 10 views.
    Part sheets only for objects whose split the user rated Good (parts_to_thor.py builds no others)."""
    env.reset(ep)
    scene, crops, letters = env.scene_view()
    sheets = env.inspect_all_levels(parts=parts)
    os.makedirs(rdir, exist_ok=True)
    scene.save(os.path.join(rdir, "scene.png"))
    nparts = {}
    for k, c in zip(sorted(letters), crops):
        c.save(os.path.join(rdir, f"crop_{k}.png"))
        sh = sheets[letters[k]]
        caption(sh["object"], f"Object {k}: 10 views").save(os.path.join(rdir, f"inspect_{k}.png"))
        if sh["parts"] is not None:
            caption(sh["parts"], f"Object {k}: its parts").save(os.path.join(rdir, f"parts_{k}.png"))
        for n, ps in enumerate(sh["part_sheets"]):
            caption(ps, f"Object {k}, part {n + 1}: 10 views").save(os.path.join(rdir, f"part_{k}_{n + 1}.png"))
        nparts[k] = len(sh["part_sheets"])
    json.dump({"letters": letters, "instance": dict(env.instance), "target_id": env.target_id, "view": env.scene_pose,
               "sheets": True, **({"parts": nparts} if parts else {})}, open(os.path.join(rdir, "meta.json"), "w"))
    if out:
        sheet(scene, crops).save(os.path.join(out, f"{os.path.basename(rdir)}.png"))


def serve(lay, text):
    """images for the requests in a reply: [(request, image)]"""
    got, seen = [], set()
    for kind, letter, num in requests_in(text):
        kind, letter = kind.upper(), letter.upper()
        if letter not in lay.letters:
            continue
        if kind == "INSPECT":
            key, name = ("INSPECT", letter), f"inspect_{letter}.png"
        elif kind == "PARTS" or not num:
            key, name = ("PARTS", letter), f"parts_{letter}.png"
        else:
            if not 1 <= int(num) <= lay.n_parts(letter):
                continue
            key, name = ("PART", letter, int(num)), f"part_{letter}_{int(num)}.png"
        if key not in seen and os.path.isfile(os.path.join(lay.dir, name)):
            seen.add(key)
            got.append((" ".join(map(str, key)), lay.img(name)))
    return got


def converse(client, model, ep, lay, task_sentence):
    """the model's answer under the episode's inspection levels: forced sheets come with the question; optional ones
    are served on request (INSPECT / PARTS / PART lines) for up to MAX_ROUNDS rounds. Returns (raw replies, requests)"""
    obj, part = levels(ep)
    L = sorted(lay.letters)
    images = lay.scene_and_crops()
    extra = ""
    if obj == "forced":
        extra += INSPECT_TEXT
        images += [lay.img(f"inspect_{k}.png") for k in L]
    if part == "forced":
        extra += FORCED_PART_TEXT
        images += [lay.img(f"parts_{k}.png") for k in L if os.path.isfile(os.path.join(lay.dir, f"parts_{k}.png"))]
    opts = ([OPT_OBJ] if obj == "optional" else []) + ([OPT_PART] if part == "optional" else [])
    if opts:
        extra += OPTIONAL_TEXT.format(opts="; ".join(opts), rounds=MAX_ROUNDS)
    text = PROMPT_V2.format(task_sentence=task_sentence, letters=", ".join(L), inspect=extra)
    history, raws, requests = [], [], []
    for rnd in range(MAX_ROUNDS + 1):
        raw = ask(client, model, text, images, history)
        raws.append(raw)
        if not opts or parse_choice(raw) is not None:
            break
        got = [(q, im) for q, im in serve(lay, raw) if (obj == "optional" or not q.startswith("INSPECT"))
               and (part == "optional" or q.startswith("INSPECT"))]
        if not got or rnd == MAX_ROUNDS:
            break
        requests.append([q for q, _ in got])
        history += [{"role": "user", "content": [{"type": "text", "text": text}] +
                     [{"type": "image_url", "image_url": {"url": data_uri(i)}} for i in images]},
                    {"role": "assistant", "content": raw}]
        images = [im for _, im in got]
        last = rnd + 1 == MAX_ROUNDS
        text = ("Here are the images you asked for, in this order: " + "; ".join(q for q, _ in got) + ". "
                + ("This was your last chance to look; now answer, ending with ANSWER: <letter> or ANSWER: NONE."
                   if last else "Ask for more, or answer, ending with ANSWER: <letter> or ANSWER: NONE."))
    return raws, requests


def main():
    from openai import OpenAI
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="omit with --render_only")
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip_done", action="store_true", help="keep results already in results.json, run the rest")
    ap.add_argument("--render_only", action="store_true", help="render every layout (AI2-THOR), ask no model")
    ap.add_argument("--conditions", default="", help="comma-separated inspection id suffixes to run, e.g. insp0,insp1")
    ap.add_argument("--no_render", action="store_true",
                    help="never start AI2-THOR: wait for a --render_only pass to render each layout")
    # 2026-12-31 (user: "run as fast as possible"): --shard i/n splits the layouts of a --render_only pass between n
    # AI2-THOR workers (all on THOR_GPU); --workers runs that many episodes' model calls at once
    ap.add_argument("--sim", default="thor", choices=["thor", "robocasa"],
                    help="whose renders to use: robocasa = runs/_renders_robocasa (embodied/robocasa/pilot.py --all), with --no_render")
    ap.add_argument("--provider", default="openrouter", choices=["openrouter", "hf"],
                    help="hf: Hugging Face router (model ids as on HF, e.g. Qwen/Qwen4-35B-A3B)")
    ap.add_argument("--max_tokens", type=int, default=2000)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--claim", action="store_true", help="--render_only: take any unclaimed layout (shared queue)")
    args = ap.parse_args()
    global MAX_TOKENS
    MAX_TOKENS = args.max_tokens
    eps = [e for e in json.load(open(args.episodes)) if "missing" not in e]
    if args.only:
        eps = [e for e in eps if e["id"] in args.only.split(",")]
    if args.conditions:
        eps = [e for e in eps if e["id"].split("__")[-1] in args.conditions.split(",")]
    need_parts = lambda e: levels(e)[1] != "none"  # noqa: E731
    stem = os.path.splitext(os.path.basename(args.episodes))[0]
    # 2026-12-26: every layout's images are kept in runs/_renders/<episodes stem>/<layout id>/ so that all models see
    # the same images and later models need no AI2-THOR
    renders = os.path.join(ROOT, "runs", "_renders" if args.sim == "thor" else "_renders_robocasa", stem)
    assert args.sim == "thor" or args.no_render, "RoboCasa layouts are rendered by embodied/robocasa/pilot.py --all"
    env = None

    def layout(ep, parts):
        nonlocal env
        rdir = os.path.join(renders, ep.get("layout_id", ep["id"]))
        while True:
            if os.path.isfile(os.path.join(rdir, "meta.json")):
                lay = Layout(rdir)
                if lay.complete(parts):
                    return lay
            if args.no_render:
                if os.path.isfile(os.path.join(rdir, "FAILED")):  # written by the --render_only pass
                    raise RuntimeError(open(os.path.join(rdir, "FAILED")).read().strip())
                time.sleep(30)
                continue
            if env is None:
                env = ToolSelectionEnv(gpu=int(os.environ.get("THOR_GPU", 0)))
            render_layout(env, ep, rdir, parts=parts)

    if args.render_only:
        done = set()
        n_rendered = 0
        si, sn = map(int, args.shard.split("/"))
        order = list(dict.fromkeys(e.get("layout_id", e["id"]) for e in eps))
        mine = set(order[si::sn])
        for ep in eps:
            key = ep.get("layout_id", ep["id"])
            if key in done or (key not in mine and not args.claim):
                continue
            done.add(key)
            if args.claim:  # 2026-12-31: workers on several GPUs share one queue; a layout is claimed by one of them
                rdir = os.path.join(renders, key)
                if os.path.isfile(os.path.join(rdir, "meta.json")) and Layout(rdir).complete(
                        any(need_parts(e) for e in eps if e.get("layout_id", e["id"]) == key)):
                    continue
                os.makedirs(rdir, exist_ok=True)
                try:
                    os.close(os.open(os.path.join(rdir, ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                except FileExistsError:
                    continue
            try:
                layout(ep, any(need_parts(e) for e in eps if e.get("layout_id", e["id"]) == key))
                print(f"{key}: rendered", flush=True)
                n_rendered += 1
                if n_rendered % 12 == 0 and env is not None:  # 2026-12-31: AI2-THOR grows to ~2.7 GB GPU memory;
                    env.close()                               # a fresh controller every 12 layouts keeps it bounded
                    env = None
            except Exception as e:  # noqa: BLE001
                print(f"{key}: FAILED {e!r}", flush=True)
                os.makedirs(os.path.join(renders, key), exist_ok=True)
                open(os.path.join(renders, key, "FAILED"), "w").write(f"render failed: {e!r}")
                try:  # a crashed controller: start a fresh one for the next layout
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
                env = None
        if env is not None:
            env.close()
        return

    if args.provider == "hf":  # 2026-12-31 (user): Hugging Face inference router when it serves the model (free)
        tok = os.environ.get("HF_TOKEN") or open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
        client = OpenAI(api_key=tok, base_url="https://router.huggingface.co/v1")
    else:
        client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")
    out = os.path.join(ROOT, "runs", args.model.replace("/", "_"), stem + "__static" + ("" if args.sim == "thor" else "_robocasa"))
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "results.json")
    old = json.load(open(path)) if os.path.isfile(path) else []
    if args.skip_done:
        results = [r for r in old if "error" not in r]
        done_ids = {r["episode"] for r in results}
        eps = [e for e in eps if e["id"] not in done_ids]
    else:  # --only reruns (e.g. episodes with no answer) replace those episodes in the existing results
        results = [r for r in old if r["episode"] not in {e["id"] for e in eps}] if args.only else []
    print(f"{len(eps)} episodes to run, {len(results)} kept", flush=True)
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()

    def run_one(ep):
        try:
            lay = layout(ep, need_parts(ep))
        except RuntimeError as e:
            print(f"{ep['id']}: {e}", flush=True)
            with lock:
                results.append({"episode": ep["id"], "error": str(e)})
            return
        letters, instance, target_id = lay.letters, lay.meta["instance"], lay.meta["target_id"]
        task_sentence = ep["task"].replace("Find it, pick it up, and say done.", "").strip()
        if ep.get("allow_none"):
            raws, requests = converse(client, args.model, ep, lay, task_sentence)
        else:
            raws, requests = [ask(client, args.model, PROMPT.format(task_sentence=task_sentence),
                                  lay.scene_and_crops())], []
        raw = raws[-1]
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
             "inspect_obj": levels(ep)[0], "inspect_part": levels(ep)[1], "requests": requests,
             "letters": {k: inv[v] for k, v in letters.items()}, "view": lay.meta["view"], "raw": raw,
             **({"raw_turns": raws} if len(raws) > 1 else {})}
        nq = sum(len(q) for q in requests)
        print(f"{ep['id']}: chose {choice} ({r['chosen_asset']}){f' after {nq} requests' if nq else ''} -> "
              f"{'SUCCESS' if r['success'] else 'FAIL'}", flush=True)
        with lock:
            results.append(r)
            json.dump(results, open(path + ".tmp", "w"), indent=2)
            os.replace(path + ".tmp", path)

    def safe(ep):
        try:
            run_one(ep)
        except Exception as e:  # noqa: BLE001
            print(f"{ep['id']}: crashed {e!r}", flush=True)
            with lock:
                results.append({"episode": ep["id"], "error": repr(e)})
    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        list(pool.map(safe, eps))
    json.dump(results, open(path, "w"), indent=2)
    if env is not None:
        env.close()
    ok = [r for r in results if "error" not in r]
    print(f"\n{sum(r['success'] for r in ok)}/{len(ok)} correct -> {out}/results.json", flush=True)


if __name__ == "__main__":
    main()

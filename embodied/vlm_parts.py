"""
Name an object's functional parts with a vision model and draw them with the image model (2026-12-16), as input for
part-level 3D (user: P3-SAM split the comb's teeth across several parts; "treat things like the teeth/tines as one
cohesive part"). Two outputs per object, both aligned with the source photo:
  partmap.png       the photo recoloured so each named part is one flat colour (approach A: label the mesh faces / give
                    X-Part one box per named part)
  isolated/<k>.png  the photo with everything except part k erased, the part kept exactly in place, hidden portions
                    completed (approach B: mesh each part separately, then re-assemble)
  parts.json        [{name, colour, description}]
Usage (from nvrd/): OPENROUTER_API_KEY=... venv/bin/python embodied/vlm_parts.py <source.png> <out_dir> "<task>"
"""
import base64
import json
import os
import re
import sys

import requests

BASE = "https://openrouter.ai/api/v1"
VLM = os.environ.get("PARTS_VLM", "openai/gpt-6-astra")
IMAGE_MODEL = os.environ.get("PARTS_IMAGE_MODEL", "openai/gpt-image-2.6-sunburst")
COLOURS = [("red", "#e6194b"), ("green", "#3cb44b"), ("blue", "#4363d8"), ("yellow", "#ffe119"), ("purple", "#911eb4"),
           ("orange", "#f58231"), ("cyan", "#42d4f4"), ("magenta", "#f032e6")]

NAME_PROMPT = (
    "This object is used for {task}. List its functional parts: the pieces a person would name when explaining how it "
    "is held and used. Treat repeated elements (teeth, tines, bristles, slats, ribs) as ONE part, even when they are "
    "physically separate. Use between 2 and 6 parts, together covering the whole object, without overlaps. "
    'Respond with JSON only: {{"parts": [{{"name": "short name", "description": "where it is in the image"}}]}}')
MAP_PROMPT = (
    "Recolour this object so that each of its parts is one flat, solid colour with no shading or texture: {assign}. "
    "Keep the object's exact shape, size, position and outline unchanged, every edge in the same place. Plain white "
    "background, nothing else in the image.")
ISOLATE_PROMPT = (
    "Erase everything in this image except the {name} ({description}). Keep the {name} exactly where it is, at the "
    "same size, angle and position, with the same colours and material, and complete any portion of it that was "
    "hidden behind other parts. Plain white background, nothing else in the image.")


def key():
    return os.environ.get("OPENROUTER_API_KEY") or sys.exit("set OPENROUTER_API_KEY")


def data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def ask_json(png: bytes, text: str) -> dict:
    content = [{"type": "image_url", "image_url": {"url": data_url(png)}}, {"type": "text", "text": text}]
    for _ in range(3):
        r = requests.post(f"{BASE}/chat/completions", timeout=300, headers={"Authorization": f"Bearer {key()}"},
                          json={"model": VLM, "max_tokens": 4000, "messages": [{"role": "user", "content": content}]})
        if r.status_code in (401, 402, 403):
            sys.exit(f"HTTP {r.status_code} {r.text[:200]}")
        if r.status_code == 200:
            m = re.search(r"\{.*\}", r.json()["choices"][0]["message"].get("content") or "", re.S)
            if m:
                return json.loads(m.group(0))
    raise RuntimeError("no JSON from the vision model")


def edit(png: bytes, prompt: str) -> bytes:
    body = {"model": IMAGE_MODEL, "prompt": prompt, "quality": "high", "aspect_ratio": "1:1", "n": 1,
            "input_references": [{"type": "image_url", "image_url": {"url": data_url(png)}}]}
    last = None
    for _ in range(3):
        r = requests.post(f"{BASE}/images", json=body, timeout=300, headers={"Authorization": f"Bearer {key()}"})
        if r.status_code == 200:
            return base64.b64decode(r.json()["data"][0]["b64_json"])
        last = f"HTTP {r.status_code}: {r.text[:200]}"
        if r.status_code in (401, 402, 403):
            sys.exit(last)
    raise RuntimeError(last)


def main():
    src, out, task = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(os.path.join(out, "isolated"), exist_ok=True)
    png = open(src, "rb").read()
    parts = ask_json(png, NAME_PROMPT.format(task=task))["parts"][:len(COLOURS)]
    for p, (cname, hexc) in zip(parts, COLOURS):
        p["colour"], p["hex"] = cname, hexc
    print("parts:", "; ".join(f"{p['name']} ({p['colour']}): {p['description']}" for p in parts), flush=True)
    json.dump(parts, open(os.path.join(out, "parts.json"), "w"), indent=2)
    assign = "; ".join(f"the {p['name']} ({p['description']}) {p['colour']} {p['hex']}" for p in parts)
    open(os.path.join(out, "partmap.png"), "wb").write(edit(png, MAP_PROMPT.format(assign=assign)))
    print("partmap done", flush=True)
    for k, p in enumerate(parts):
        open(os.path.join(out, "isolated", f"{k}.png"), "wb").write(
            edit(png, ISOLATE_PROMPT.format(name=p["name"], description=p["description"])))
        print(f"isolated {k}: {p['name']}", flush=True)


if __name__ == "__main__":
    main()

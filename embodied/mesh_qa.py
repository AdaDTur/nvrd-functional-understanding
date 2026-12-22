"""
External check of the review meshes (2026-12-12, user: some meshes are problematic or have extra parts, e.g. the
water_plant part-removal mesh, whose drop shadow became a floating slab).

For each mesh (embodied/assets/review/<name>/visual_textured.glb, else visual.glb): render 4 views (front, right,
back, left; three.js in a headless browser, CPU only, embodied/viewer/render_views.html), then ask an external
vision model (JUDGE, not the 3D generator) to compare them with the source image and report
  extra_parts    pieces not in the source object (e.g. a floating slab from a drop shadow, background, a base)
  missing_parts  parts of the object in the source image that are missing or badly cut off in the mesh
  broken         holes, blobs, melted / fused regions, spikes, a flat billboard instead of a solid object
  verdict        ok | minor | bad, and a one-sentence summary
Outputs: embodied/assets/review/mesh_qa.json, and per mesh qa_views.png (source + the 4 views)
Usage (from nvrd/): OPENROUTER_API_KEY=... PLAYWRIGHT_PY=<python with playwright> venv/bin/python embodied/mesh_qa.py [names...]
"""
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import requests
from PIL import Image

HERE = os.path.dirname(os.path.realpath(__file__))
REVIEW = os.path.join(HERE, "assets", "review")
DATA = os.path.join(os.path.dirname(HERE), "affordance-test", "data")
OUT = os.path.join(REVIEW, "mesh_qa.json")
JUDGE = os.environ.get("MESH_QA_JUDGE", "openai/gpt-6-astra")
VIEWS = [[0, 12], [90, 12], [180, 12], [270, 12]]
PROMPT = (
    "The FIRST image is a photo of an object. The other images are 4 renders (front, right side, back, left side) of a "
    "3D mesh that was reconstructed automatically from that photo. Judge ONLY whether the mesh is a faithful 3D "
    "version of the object in the photo (colour/texture quality does not matter, and an untextured grey mesh is fine).\n"
    "Report:\n- extra_parts: anything in the mesh that is not part of the object, e.g. a floating slab or disc from a "
    "drop shadow, a piece of background, a base or stand that is not in the photo, stray fragments\n"
    "- missing_parts: parts of the object in the photo that are missing, truncated or badly cut off in the mesh\n"
    "- broken: holes, blobs, melted or fused regions, spikes, or a paper-thin billboard instead of a solid object\n"
    "- verdict: ok (faithful), minor (small issues, still clearly the same object) or bad (should be regenerated)\n"
    'Respond with JSON only: {"extra_parts": ["..."], "missing_parts": ["..."], "broken": ["..."], '
    '"verdict": "ok|minor|bad", "summary": "one sentence"}')


def source_image(name: str) -> str:
    oid, pert, k = name.split("__")
    if pert == "original":
        return os.path.join(DATA, oid, f"{oid}.png")
    if pert == "canonical":  # generate_canonical.py
        return os.path.join(DATA, oid, "canonical", "canonical.png")
    return os.path.join(DATA, oid, pert, f"{k}.png")


def render_all(names: list, paths: dict = None) -> dict:
    """{name: [png bytes x 4]} via a headless browser (separate python with playwright, CPU WebGL).
    paths optionally maps a name to a specific .glb (e.g. seed candidates, retry_seeds.py)."""
    tmp = tempfile.mkdtemp(prefix="meshqa_")
    shutil.copy(os.path.join(HERE, "viewer", "render_views.html"), os.path.join(tmp, "render.html"))
    os.makedirs(os.path.join(tmp, "m"))
    for n in names:
        f = (paths or {}).get(n) or os.path.join(REVIEW, n, "visual_textured.glb")
        if not os.path.isfile(f):
            f = os.path.join(REVIEW, n, "visual.glb")
        os.symlink(f, os.path.join(tmp, "m", f"{n}.glb"))
    script = f"""
import base64, json, subprocess, sys, time
from playwright.sync_api import sync_playwright
srv = subprocess.Popen([sys.executable, "-m", "http.server", "8799", "--directory", {tmp!r}],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
out = {{}}
try:
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        pg = b.new_page(); pg.goto("http://localhost:8799/render.html"); pg.wait_for_timeout(1500)
        for n in {names!r}:
            out[n] = pg.evaluate("([u, v]) => renderViews(u, v)", [f"m/{{n}}.glb", {VIEWS!r}])
        b.close()
finally:
    srv.terminate()
json.dump(out, open({os.path.join(tmp, "views.json")!r}, "w"))
"""
    subprocess.run([os.environ.get("PLAYWRIGHT_PY", "python3"), "-c", script], check=True)
    views = json.load(open(os.path.join(tmp, "views.json")))
    shutil.rmtree(tmp, ignore_errors=True)
    return {n: [base64.b64decode(u.split(",")[1]) for u in us] for n, us in views.items()}


def ask(images: list) -> dict:
    content = [{"type": "text", "text": PROMPT}] + [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}} for b in images]
    for attempt in range(4):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=300,
                              headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                              json={"model": JUDGE, "max_tokens": 4000, "messages": [{"role": "user", "content": content}]})
            if r.status_code == 200:
                t = r.json()["choices"][0]["message"].get("content") or ""
                m = re.search(r"\{.*\}", t, re.S)
                if m:
                    return json.loads(m.group(0))
            elif r.status_code in (401, 402, 403):
                sys.exit(f"HTTP {r.status_code} {r.text[:200]}")
        except (requests.RequestException, ValueError):
            pass
        time.sleep(5 * (attempt + 1))
    return {"verdict": "error"}


def png(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


def main():
    names = [a for a in sys.argv[1:]] or sorted(
        d for d in os.listdir(REVIEW) if os.path.isfile(os.path.join(REVIEW, d, "visual.glb")))
    views = render_all(names)
    results = json.load(open(OUT)) if os.path.isfile(OUT) else {}
    for n in names:
        src = Image.open(source_image(n)).convert("RGB").resize((512, 512))
        imgs = [png(src)] + views[n]
        sheet = Image.new("RGB", (512 * 5, 512), "white")
        for i, b in enumerate(imgs):
            sheet.paste(Image.open(io.BytesIO(b)).convert("RGB"), (512 * i, 0))
        sheet.save(os.path.join(REVIEW, n, "qa_views.png"))
        v = ask(imgs)
        v["textured"] = os.path.isfile(os.path.join(REVIEW, n, "visual_textured.glb"))
        results[n] = v
        print(f"{n:32s} {v.get('verdict', '?'):6s} {v.get('summary', '')}", flush=True)
    json.dump(results, open(OUT, "w"), indent=2)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

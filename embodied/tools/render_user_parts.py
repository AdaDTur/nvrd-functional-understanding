"""Contact sheet of every hand-drawn part split: outlines on the photo | 2D interpretation | 3D assembled | 3D exploded
(coloured by part), via the review page's part viewer in a headless browser. Run with the playwright venv."""
import json
import os
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

S = os.path.dirname(os.path.realpath(__file__))
SITE = "/shared/nas/data/m1/adadt2/prolific-novel-concepts/perturbation-study"
NV = "/shared/nas/data/m1/adadt2/nvrd"
idx = json.load(open(os.path.join(SITE, "meshes", "parts.json")))
items = [k for k, v in idx.items() if v.get("split") and v["split"].get("source") == "hand-drawn regions"]
only = sys.argv[1:]
if only:
    items = [k for k in items if k in only]
srv = subprocess.Popen([sys.executable, "-m", "http.server", "8840", "--directory", SITE],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
shots = {}
try:
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport={"width": 1300, "height": 1000})
        pg.route(__import__("re").compile(r"script\.google\.com"), lambda r: r.abort())  # never send rows to the study sheet
        pg.goto("http://localhost:8840/review.html#meshes")
        pg.wait_for_timeout(6000)
        for it in items:
            pg.select_option("#p-obj", it)
            pg.wait_for_timeout(4500)
            if pg.get_attribute("#pm-split", "aria-pressed") != "true":
                pg.click("#pm-split")
                pg.wait_for_timeout(4500)
            pg.check("#p-bypart")
            for ex in ("0", "100"):
                pg.fill("#p-explode", ex)
                pg.dispatch_event("#p-explode", "input")
                pg.wait_for_timeout(900)
                f = os.path.join(S, f"ups_{it}_{ex}.png")
                pg.locator("#pv").screenshot(path=f)
                shots[(it, ex)] = f
        b.close()
finally:
    srv.terminate()
# assemble with PIL in the nvrd venv
json.dump({"items": items, "shots": {f"{k[0]}|{k[1]}": v for k, v in shots.items()}}, open(os.path.join(S, "ups.json"), "w"))

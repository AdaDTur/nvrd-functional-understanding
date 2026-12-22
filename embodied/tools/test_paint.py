import json, subprocess, sys, time
from playwright.sync_api import sync_playwright
SITE = "/shared/nas/data/m1/adadt2/prolific-novel-concepts/perturbation-study"
S = sys.argv[1]
srv = subprocess.Popen([sys.executable, "-m", "http.server", "8841", "--directory", SITE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
posts = []
try:
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport={"width": 1300, "height": 1000})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        def block(route):
            posts.append(route.request.post_data); route.abort()
        pg.route("**/script.google.com/**", block)
        pg.goto("http://localhost:8841/review.html#meshes"); pg.wait_for_timeout(5000)
        pg.select_option("#p-obj", "comb_hair__original__0"); pg.wait_for_timeout(3000)
        pg.click("#pm-split"); pg.wait_for_timeout(6000)
        print("paint panel hidden:", pg.eval_on_selector("#paint", "e => e.hidden"))
        pg.click("#pt-toggle")
        pg.select_option("#pt-part", "1")
        box = pg.eval_on_selector("#pv canvas", "e => { const r = e.getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; }")
        x, y, w, h = box
        pg.mouse.move(x + w * 0.35, y + h * 0.55); pg.mouse.down()
        for k in range(25):
            pg.mouse.move(x + w * (0.35 + 0.012 * k), y + h * 0.55, steps=2)
        pg.mouse.up(); pg.wait_for_timeout(800)
        print("status:", pg.inner_text("#pt-status"))
        st = pg.evaluate("() => { for (const k of Object.keys(localStorage)) if (k.startsWith('part-paint-')) return localStorage.getItem(k); }")
        pg.screenshot(path=f"{S}/paint_test.png")
        pg.click("#pt-save"); pg.wait_for_timeout(1500)
        print("after save:", pg.inner_text("#pt-status"))
        print("errors:", errs)
        json.dump({"strokes": json.loads(st) if st else []}, open(f"{S}/paint_test.json", "w"))
        print("strokes:", len(json.loads(st)) if st else 0, "points:", sum(len(s["points"]) for s in json.loads(st)) if st else 0)
        b.close()
finally:
    srv.terminate()
print("blocked posts:", len(posts), (posts[0] or "")[:200] if posts else "")

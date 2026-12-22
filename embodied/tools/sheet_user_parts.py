"""Assemble the contact sheet from render_user_parts.py's screenshots (run with the nvrd venv)."""
import json
import os

from PIL import Image, ImageDraw

S = os.path.dirname(os.path.realpath(__file__))
SITE = "/shared/nas/data/m1/adadt2/prolific-novel-concepts/perturbation-study"
NV = "/shared/nas/data/m1/adadt2/nvrd"
d = json.load(open(os.path.join(S, "ups.json")))
items = {it["key"]: it for it in json.load(open(os.path.join(SITE, "regions_items.json")))}
H = 300
rows = []
for it in d["items"]:
    reg = json.load(open(os.path.join(NV, "embodied", "assets", "review", it, "user_parts", "regions.json")))
    img = items[it]["image"] if it in items else f"images/{it}.jpg"
    ph = Image.open(os.path.join(SITE, img)).convert("RGB")
    dr = ImageDraw.Draw(ph)
    cols = [(230, 25, 75), (60, 180, 75), (67, 99, 216), (245, 130, 49), (145, 30, 180), (66, 212, 244)]
    for k, r in enumerate(reg["regions"]):
        pts = [(x * ph.width, y * ph.height) for x, y in r["points"]]
        dr.line(pts + [pts[0]], fill=cols[k % len(cols)], width=3)
    lab = Image.open(os.path.join(NV, "embodied", "assets", "review", it, "user_parts", "labels_2d.png")).convert("RGB")
    a = Image.open(d["shots"][f"{it}|0"]).convert("RGB")
    e = Image.open(d["shots"][f"{it}|100"]).convert("RGB")
    tiles = [ph.resize((H, H)), lab.resize((H, H)), a.resize((int(a.width * H / a.height), H)),
             e.resize((int(e.width * H / e.height), H))]
    row = Image.new("RGB", (sum(t.width for t in tiles), H + 24), "white")
    x = 0
    for t in tiles:
        row.paste(t, (x, 24))
        x += t.width
    ImageDraw.Draw(row).text((6, 4), f"{it}:  " + ", ".join(r["name"] for r in reg["regions"]), fill=(0, 0, 0))
    rows.append(row)
W = max(r.width for r in rows)
sheet = Image.new("RGB", (W, sum(r.height for r in rows)), "white")
y = 0
for r in rows:
    sheet.paste(r, (0, y))
    y += r.height
sheet.save(os.path.join(S, "user_parts_sheet.jpg"), quality=85)
print(len(rows), "rows")

"""
Extra views for multi-view reconstruction (Hunyuan3D-2mv), 2026-12-15: for a review mesh that single-view Hunyuan3D-2
keeps getting wrong (peel_vegetable__deform__5: bad after 4 seeds), draw the same object from the left, back and right
with gpt-image (image edit with the source image as the reference). Hunyuan3D-2mv's view names: front (the source),
left (the object turned 90 degrees clockwise, seen from above), back (180), right (270).

Output: embodied/assets/review_seeds/<name>/mv/{front,left,back,right}.png + views.png (contact sheet)
Usage (from nvrd/): OPENROUTER_API_KEY=... venv/bin/python embodied/multiview_views.py <name>
"""
import os
import shutil
import sys

from PIL import Image

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "affordance-test", "code", "image_generation"))
import mesh_qa as mq  # noqa: E402
from generate_affordance_guided import generate_image, white_border  # noqa: E402

VIEWS = {
    "left": "turned 90 degrees clockwise (as seen from above), so we now see its left side",
    "back": "turned 180 degrees, so we now see it from directly behind",
    "right": "turned 90 degrees counter-clockwise (as seen from above), so we now see its right side",
}
PROMPT = ("Show this exact same object {turn}. Keep every part, its shape, size, colours and materials exactly the "
          "same; only the viewpoint changes. Same camera height and distance, plain white background, no shadow, no "
          "text, only this one object.")


def main():
    name = sys.argv[1]
    key = os.environ.get("OPENROUTER_API_KEY") or sys.exit("set OPENROUTER_API_KEY")
    out = os.path.join(HERE, "assets", "review_seeds", name, "mv")
    os.makedirs(out, exist_ok=True)
    front = os.path.join(out, "front.png")
    shutil.copy(mq.source_image(name), front)
    for view, turn in VIEWS.items():
        for t in range(1, 4):
            png, err = generate_image(key, PROMPT.format(turn=turn), refs=[front])
            if png is None:
                print(f"{view}: try {t} failed: {err}", flush=True)
                continue
            open(os.path.join(out, f"{view}.png"), "wb").write(png)
            if white_border(png):
                print(f"{view}: ok", flush=True)
                break
            print(f"{view}: try {t} background not white", flush=True)
    W = 384
    sheet = Image.new("RGB", (W * 4, W), "white")
    for i, v in enumerate(["front", "left", "back", "right"]):
        f = os.path.join(out, f"{v}.png")
        if os.path.isfile(f):
            sheet.paste(Image.open(f).convert("RGB").resize((W, W)), (i * W, 0))
    sheet.save(os.path.join(out, "views.png"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

"""
Canonical (vanilla) versions of the affordance-guided objects (2026-12-15, user: "a proper soup ladle for the novel
ladle, a proper set of gardening shears for the cut_plant one, etc"): one standard, ordinary example of each object's
tool category, drawn with the same image model, for comparison with the novel object (and as a 3D mesh,
embodied/batch_originals_canonical.py).

Prompt per object: a realistic product photo of a standard, ordinary <tool> (TOOL_NAMES, with CANONICAL_NAMES
overrides), the most typical everyday design, plain white background, no shadow, no text, only that object.
A try is redone (up to MAX_TRIES) if the border is not white (white_border).
Output: data/<id>/canonical/canonical.png (kept apart from the novel object's data/<id>/<id>.png)
Usage (from nvrd/affordance-test/): OPENROUTER_API_KEY=... ../venv/bin/python code/image_generation/generate_canonical.py [ids...]
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, os.path.join(HERE, "code", "image_generation"))
from generate_affordance_guided import TOOL_NAMES, generate_image, white_border  # noqa: E402

DATA = os.path.join(HERE, "data")
CANONICAL_NAMES = {"scoop_stir_soup": "soup ladle", "hammer_nail": "claw hammer"}
PROMPT = ("A realistic product photo of a standard, ordinary {tool}: the most typical everyday design, nothing "
          "unusual about its shape, colours or materials. Plain white background, no shadow, no text, only this one "
          "object.")
MAX_TRIES = 3


def main():
    ids = sys.argv[1:] or sorted(d for d in os.listdir(DATA) if os.path.isfile(os.path.join(DATA, d, f"{d}.png")))
    key = os.environ.get("OPENROUTER_API_KEY") or sys.exit("set OPENROUTER_API_KEY")
    for oid in ids:
        tool = CANONICAL_NAMES.get(oid, TOOL_NAMES[oid])
        out = os.path.join(DATA, oid, "canonical", "canonical.png")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for t in range(1, MAX_TRIES + 1):
            png, err = generate_image(key, PROMPT.format(tool=tool))
            if png is None:
                print(f"{oid}: try {t} failed: {err}", flush=True)
                continue
            with open(out, "wb") as f:
                f.write(png)
            if white_border(png):
                print(f"{oid}: {tool} -> {os.path.relpath(out, HERE)}", flush=True)
                break
            print(f"{oid}: try {t} background not white, retrying", flush=True)


if __name__ == "__main__":
    main()

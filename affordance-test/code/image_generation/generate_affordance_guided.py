"""
Affordance-guided novel objects: text-to-image generation with a judge that EDITS THE WHOLE PROMPT
before each retry. The only image-generation script for this project (it replaced
generate_affordance_edits.py, generate_affordance_edits_openai.py and
generate_affordance_only_test.py on 2026-11-10; those live in git history).

Two ways to define an object:
  scenario (default)   a real-world task from SCENARIOS, e.g. "watering a plant", with the real tool
                       category it must not resemble ("watering cans") and what to leave out
  --affordance-only    a bare verb from synthia_affordances_clustered.txt, e.g. "pump"

Each attempt:
  1. generate: openai/gpt-image-2.6-sunburst (newest gpt-image) via OpenRouter's Image API (one square image, white background)
  2. blind look: the judge sees ONLY the image and guesses its use (top 3), before learning the task.
     This is the direct test of whether the function is evident.
  3. review: told the task, the judge scores five criteria, all required to PASS:
       evident  -- the blind guesses name this task (or a clear equivalent)
       correct  -- it would mechanically accomplish this specific task
       specific -- it is built for this task, not a generic vessel/handle/platform that suits many
       correct  is judged as a plausible product concept, not proof of precision (an earlier,
                stricter wording failed every measure_length attempt and piled on mechanism)
       novel    -- a distinctive, unusual version rather than an ordinary stock tool (2026-11-23: the
                goal is somewhat novel, unique versions of existing tools that are then perturbed
                further; no special treatment of a "working part" anywhere in the workflow).
       no_text  -- no text, numbers, labels, arrows, icons or screens: shape alone conveys use
                (generated readouts like "248.6 mm" let the blind look pass by reading)
     Rewrites must fix problems with the simplest form and fewest parts.
     On FAIL it returns a complete revised prompt (the previous prompt edited to fix the failing
     criteria, aware of all earlier attempts), which the next attempt uses verbatim.
  4. pool test: three vision models outside the study roster (LABELERS) each pick the object's task
     from 15 options: the intended task plus 14 random others from the pool (the scenario tasks, or
     the synthia vocabulary in --affordance-only mode), shuffled, drawn fresh per labeler.
     Fewer than MIN_POOL_CORRECT (default 1) right = FAIL, and the judge's rewrite must steer the
     object away from the tasks they picked instead.
Only the final image is kept (<id>.png); every attempt's prompt, blind guesses, pool picks and
scores are recorded in the manifest.

Usage (from affordance-test/; any python3, it re-execs under ../venv and reads OPENROUTER_API_KEY
from .env unless exported):
    python3 code/image_generation/generate_affordance_guided.py                 # scenarios not in KEEP
    python3 code/image_generation/generate_affordance_guided.py cut_food dig_soil
    python3 code/image_generation/generate_affordance_guided.py --affordance-only pump tie
    python3 code/image_generation/generate_affordance_guided.py --primary cut_food dig_soil   # see PRIMARY_PARTS
    python3 code/image_generation/generate_affordance_guided.py --novel cut_food dig_soil     # current approach
    V2_MAX_ATTEMPTS=8 ...                                                        # default 6 attempts
Output (every mode except --affordance-only):
    data/<id>/<id>.png (last attempt; earlier ones not kept; perturbations go next to it, see perturb_objects.py)
    json/affordance_guided_objects/manifest.json (one entry per id; the strategy field records the mode)
    affordance-only: figures/affordance_only_novel_objects/<verb>.png, json/affordance_only_objects/manifest.json
Requested ids are regenerated and their image and manifest entry overwritten; --skip_passed instead
keeps any id whose entry already passed.
"""
import os
import sys

# --- self-bootstrap: re-exec under ./venv, then auto-load ./.env -- before any third-party import,
# so this works invoked with a bare system python3 that has nothing installed yet. ---
_SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
_CODE_ROOT = os.path.dirname(_SCRIPT_DIR)
for _sub in os.listdir(_CODE_ROOT):
    _p = os.path.join(_CODE_ROOT, _sub)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
HERE = os.path.dirname(_CODE_ROOT)  # affordance-test (scripts moved under code/<category>/)
_VENV_DIR = os.path.join(os.path.dirname(HERE), "venv")  # venvs live in nvrd/, one level above affordance-test
# Check sys.prefix, not sys.executable -- on this system venv/bin/python3 is a symlink to the same
# system python *binary*, so comparing executable paths never detects "not yet in the venv"; prefix
# reflects whether the interpreter was actually started as the venv (via its pyvenv.cfg), which is
# what actually matters (site-packages, i.e. whether openai/requests are importable).
if os.path.isdir(_VENV_DIR) and os.path.realpath(sys.prefix) != os.path.realpath(_VENV_DIR):
    _venv_py = os.path.join(_VENV_DIR, "bin", "python3")
    os.environ["PYTHONUNBUFFERED"] = "1"  # execv drops the original -u flag (argv doesn't carry it)
    os.execv(_venv_py, [_venv_py] + sys.argv)

_ENV_FILE = os.path.join(HERE, ".env")
if os.path.isfile(_ENV_FILE):
    with open(_ENV_FILE) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _, _v = _line.partition("=")
                os.environ.setdefault(_k.strip(), _v.strip())  # real exported env vars still win

import base64  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import requests  # noqa: E402

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_IMAGES_URL = f"{OPENROUTER_BASE_URL}/images"
# newest gpt-image model on OpenRouter (user, 2026-11-23: "use the newest gpt image models from here on out");
# 2.6-sunburst beat 2.6-flare and gpt-image-2 on how strongly it follows an edit
IMAGE_MODEL = os.environ.get("OPENROUTER_IMAGE_MODEL", "openai/gpt-image-2.6-sunburst")
ASPECT_RATIO = "1:1"  # matches the NVRD renders' native square resolution
QUALITY = os.environ.get("OPENAI_IMAGE_QUALITY", "high")
# gpt-6-astra over gpt-4o-mini: in a side-by-side the cheaper judge missed real physical errors
# (e.g. calling a visible blade "lacks a sharp edge"); astra caught them at cents per image.
JUDGE_MODEL = os.environ.get("GENERATE_JUDGE_MODEL", "openai/gpt-6-astra")
MAX_ATTEMPTS = int(os.environ.get("V2_MAX_ATTEMPTS", 6))
# Pool test: other models pick the object's task from the whole pool of tasks. Deliberately NOT the
# study's evaluated models (GPT-5.4, Molmo2, Gemma-4, Qwen3.5, Phi-3.5): filtering objects by what
# the study models get right would inflate their benchmark scores. Three different providers.
LABELERS = os.environ.get("POOL_LABELERS",
                          "anthropic/claude-haiku-5.5,x-ai/grok-4.7,mistralai/mistral-medium-3-5").split(",")
MIN_POOL_CORRECT = int(os.environ.get("MIN_POOL_CORRECT", 2))  # attempt fails if fewer labelers pick the right task (2 of 3 since 2026-11-18)
HTTP_RETRIES, HTTP_BACKOFF_S = 3, 10

# id -> (task, real tool category it must not resemble, what to leave out of the image)
SCENARIOS = {
    "water_plant": ("watering a plant", "watering cans", "the actual plant"),
    "scoop_stir_soup": ("scooping and stirring soup", "ladles", "the soup or pot or anything else"),
    "support_human_item": ("supporting a human or item", "seats or ottomans", "any human or other objects or anything else"),
    "cut_food": ("cutting food", "knives", "any food or cutting board"),
    "carry_items": ("carrying groceries or other items by hand", "bags or baskets", "any groceries or other items"),
    "dig_soil": ("digging a small hole in garden soil", "trowels or small shovels", "any soil, dirt, or plants"),
    "measure_length": ("measuring the length of an object", "rulers or tape measures", "any object being measured"),
    "comb_hair": ("detangling and combing hair", "combs or hairbrushes", "any hair or person"),
    "scratch_back": ("scratching an itch in the middle of one's own back", "back scratchers", "any person or back"),
    "open_jar_lid": ("opening a tightly sealed jar lid", "jar openers or bottle openers", "any jar or lid"),
    "pick_up_litter": ("picking up litter from the ground without bending down", "grabber tools or tongs", "any litter or ground"),
    "write_on_paper": ("writing on paper", "pens or pencils", "any paper or writing"),
    "squeeze_juice": ("squeezing juice out of a citrus fruit", "citrus juicers or reamers", "any fruit or juice"),
    "roll_dough": ("rolling out dough flat", "rolling pins", "any dough or flour"),
    "filter_particles": ("straining solid particles out of a liquid", "strainers or sieves", "any liquid or particles"),
    "scrape_ice": ("scraping ice off a car windshield", "ice scrapers", "any car, windshield, or ice"),
    "crush_garlic": ("crushing garlic cloves", "garlic presses", "any garlic or food"),
    "funnel_liquid": ("pouring liquid into a narrow-necked bottle without spilling", "funnels", "any liquid or bottle"),
    "hook_keys": ("hanging and organizing a set of keys", "key hooks or key racks", "any keys"),
    "prop_up_book": ("propping a book open to a page while reading", "book stands or bookends", "any book"),
    "insert_screw": ("driving a screw into a piece of wood", "screwdrivers or drills", "any screw or wood"),
    "peel_vegetable": ("peeling the skin off a potato", "vegetable peelers", "any potato, vegetable, or peel"),
    "grip_pull_door": ("gripping and pulling a heavy door open", "door handles or pull bars", "any door"),
    "squeeze_toothpaste": ("squeezing the last toothpaste out of a tube", "tube squeezers or wringers", "any toothpaste or tube"),
    "sharpen_pencil": ("sharpening a pencil", "pencil sharpeners", "any pencil"),
    "crack_nuts": ("cracking open walnut shells", "nutcrackers", "any nuts or shells"),
    "dispense_tape": ("tearing off a strip of adhesive tape", "tape dispensers", "any tape"),
    # strip_wire (wire strippers) replaced 2026-12-01 (user): the recognition models read it as a clamp / litter grabber
    "snip_stems": ("snipping the stems of cut flowers", "floral snips or pruning shears", "any flowers, stems or leaves"),
    "hammer_nail": ("hammering a nail into a wooden board", "hammers or mallets", "any nail or wood"),
    "pump_air": ("pumping air into a bicycle tire", "bicycle pumps or air pumps", "any tire or bicycle"),
}
# Objects kept after the user's curation; they are not regenerated by default.
# Their images are in figures/affordance_guided_novel_objects/base_images/.
KEEP = ["comb_hair", "prop_up_book", "crack_nuts", "funnel_liquid", "roll_dough", "scratch_back",
        "support_human_item", "water_plant", "pump_air"]
# pump_air came from the --affordance-only test (verb "pump"; judged PASS on attempt 2, record in
# json/affordance_only_test/manifest.json) and was added to the kept set on 2026-11-11; its image is
# base_images/pump_air.png (copied from the affordance-only run's pump.png;
# that run's figures folder no longer exists).

SCENARIO_PROMPT = (
    "Generate an image of an entirely novel object/concept that could be used for {task}. Make "
    "sure it has zero resemblance to existing {avoid}, but still has the evident functionality. "
    "Make the background white and add nothing else to the image. Do not include {exclude}. "
    "Show no text, numbers, labels, arrows, icons, logos or screens anywhere on the object; its function must come from its shape alone."
)
# --primary mode (2026-11-13): build the object AROUND a conventional working part, novel everywhere
# else. The user's hand-made comb_hair (familiar tines on an unconventional handle and colour) showed
# the function stays evident when the part that DOES the task is familiar and only the rest is new;
# the judge loop had been failing because it pushed that working part away too. id -> primary part.
PRIMARY_PARTS = {
    "scoop_stir_soup": "a deep, rounded bowl for scooping liquid",
    "cut_food": "a sharp, straight blade edge",
    "carry_items": "a sturdy hand grip that can bear a heavy load, with hooks to hang bags from",
    "dig_soil": "a pointed, scoop-shaped digging blade",
    "measure_length": "a straight edge with evenly spaced tick marks (marks only, no numbers)",
    "open_jar_lid": "a round gripping ring lined with grippy rubber that fits around a lid",
    "pick_up_litter": "a pair of jaws at the far end of a long shaft that pinch shut",
    "write_on_paper": "a fine writing tip like a pen nib",
    # The bare cone on a stand read as "a spike on a platform" (user: "a medieval torture device");
    # the juice-catching dish is also a familiar juicer part and makes it read as kitchenware.
    "squeeze_juice": "a moderately sized, ridged, cone-shaped reamer rising from a shallow dish that catches the juice",
    "filter_particles": "a fine mesh screen",
    "scrape_ice": "a flat, straight, rigid scraping edge",
    "crush_garlic": "a perforated chamber with a plunger that presses into it",
    "hook_keys": "a row of small upturned hooks",
    "insert_screw": "a cross-shaped screwdriver tip",
    "peel_vegetable": "a short, slotted peeling blade",
    "grip_pull_door": "a thick bar that the fingers can wrap around, held off the surface by two posts",
    "squeeze_toothpaste": "two parallel rollers with a narrow gap between them",
    "sharpen_pencil": "a cone-shaped hole with a small straight blade along its side",
    "dispense_tape": "a small serrated cutting edge",
    "hammer_nail": "a flat, heavy metal striking face",
    "roll_dough": "a long, smooth, cylindrical rolling surface",  # a KEEP object, regenerated on request
}
PRIMARY_PROMPT = (
    "Generate an image of an entirely novel tool that could be used for {task}. Its working part, "
    "{primary}, is what does the task: it must look and work exactly like that familiar part. "
    "Everything else, meaning the handle, body, how the parts connect and the overall silhouette, "
    "must be an unconventional design with zero resemblance to existing {avoid}. Give the tool an "
    "unexpected colour and surface texture or material, chosen so that the working part still does "
    "the task just as well (do not remove, shrink, blunt or weaken it). "
    "Make the background white and add nothing else to the image. Do not include {exclude}. "
    "Show no text, numbers, labels, arrows, icons, logos or screens anywhere on the object."
)
# --one_colour (with --primary): the whole tool, working part included, is one colour and material,
# so the working part reads as part of one unconventional object instead of a familiar metal part
# bolted onto a new handle (dig_soil's steel trowel blade still looked like a trowel). Mirrors the
# user's comb_hair, whose tines are the same green as its handle.
ONE_COLOUR_ADDON = (
    " The whole tool, including the working part, must be a single colour and a single material: "
    "the working part must not be metallic or a different colour from the rest, so it reads as part "
    "of one unconventional object. It must keep exactly the shape and effectiveness it needs for the task."
)
PRIMARY_REVIEW_NOTE = (
    "\n\nThis object is deliberately built around a conventional working part ({primary}). "
    "In revised_prompt, keep that part conventional and clearly recognisable; change only the rest "
    "(handle, body, connections, silhouette, colour, surface texture or material) to fix the failing "
    "criteria, and never in a way that removes, shrinks, blunts or weakens the working part."
)

# What the tool must still provide for its task (--novel). Without it the novelty judge's edits removed
# function the task needs: the 2026-11-17 coral ladle (attempt 1, 3/3 labelers) was
# rejected as "a bowl at the end of a long handle", and its suggested "broad coral cradle around the
# bowl" passed while losing the reach into a pot -- blind guess "holding hot food while eating".
BODY_NEEDS = {
    "scoop_stir_soup": "a long, rigid reach from the bowl to the grip, so the bowl can be lowered deep into "
                       "a pot and swept around in the soup while the hand stays well above it",
    "cut_food": "a grip placed directly above the blade, so hand pressure pushes the edge straight down "
                "through the food, with room for the knuckles above the edge",
    "carry_items": "a single grip for one hand, rigid enough to carry the full load hanging from the hooks",
    "dig_soil": "a grip in line with the blade and behind it, so the hand can push the blade down into soil "
                "and lever it back",
    "measure_length": "a long, straight, flat body that lies flat along the thing being measured",
    "open_jar_lid": "a way to grip lids of many different sizes, such as a tapering V-shaped jaw, a stepped "
                    "cone or an adjustable band, with grippy ridges wherever it touches the lid, and a "
                    "handle that sticks out sideways from it, giving leverage to twist it",
    "pick_up_litter": "a long, rigid shaft and a hand grip with a trigger or squeeze lever at the near end "
                      "that closes the jaws",
    "write_on_paper": "a slim body held like a pencil, with the tip at its lower end",
    "squeeze_juice": "a stable base or a firm grip that holds the reamer steady while fruit is pressed and "
                     "twisted onto it",
    "filter_particles": "a rim that holds the mesh taut and a handle to hold it over a container",
    "scrape_ice": "a grip behind the edge, so the hand pushes the edge forward along a flat surface",
    "crush_garlic": "two long levers joined at a hinge, so squeezing them drives the plunger into the chamber",
    "hook_keys": "a flat back that mounts against a wall, holding the hooks out from it",
    "insert_screw": "a grip in line with the tip that the hand can twist",
    "peel_vegetable": "a grip behind the blade, so the hand draws the blade along a vegetable",
    "grip_pull_door": "two flat feet on the posts that mount against a door, holding the bar off it",
    "squeeze_toothpaste": "a body that holds the two rollers together, with a knob or handle to turn them",
    "sharpen_pencil": "a body the hand can hold firmly while twisting a pencil in the hole",
    "dispense_tape": "a heavy, stable base with a spindle that holds a roll of tape",
    "hammer_nail": "a long, rigid handle at a right angle to the striking face, so it can be swung",
    "roll_dough": "a grip at each end of the roller, so both hands can press down and roll it",
}
# --novel (2026-11-18): no prescribed shape style (the organic shapes / holes brief of 2026-11-17 is
# gone at the user's request: the generator decides what makes each tool novel); colour, material and
# surface come from the NVRD banks (novel_finish), always without weakening the function. The
# prompt puts function first (2026-11-18: "novelty first" turned dig_soil into generic scoops, and the
# balanced version came out minimalist "hotel decor"), with novelty from funky textures, colours and
# shapes; BODY_NEEDS keeps the task working and the judges check practicality (criterion 6).
# Simplified 2026-11-23 (user: "make the prompt simpler to give the generating model more freedom; don't
# directly provide the visual attributes", then: no instruction to keep one identifiable part untouched).
# No assigned material / palette / body needs / working part; the judge still checks function and practicality.
# 2026-11-23, user's wording: "generate a novel looking hammer with unique color, texture, shape, while
# maintaining the actual functionality". {tool} = TOOL_NAMES[id], the ordinary tool for the task.
# 2026-11-23: in-context "before -> after" example (user): an ordinary ladle and the user's novel ladle, so the model
# copies the TRANSFORMATION, not the look (a single reference made every object pink/lavender coral).
REF_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "reference")
REFERENCE_PAIR = [os.path.join(REF_DIR, "ordinary_ladle.png"),
                  os.path.join(HERE, "data", "scoop_stir_soup", "scoop_stir_soup.png")]
USE_REFERENCES = False  # the before/after ladle pair: caused dark glowing backgrounds and anchored on "same tool,
                        # new handle"; off since 2026-11-23 (REFERENCE_PAIR kept for re-enabling)
NOVEL_PROMPT = (
    "Generate a realistic image of a novel-looking {tool} with a unique color, texture and shape: its overall "
    "silhouette should be clearly unusual and noticeably different from a standard {tool}, not just its handle or "
    "finish, while it maintains its actual functionality. Avoid the usual 'premium custom tool' look: no "
    "iridescent, holographic, anodized or polished metallic finishes. Plain white background, only this one "
    "object, no text. Do not include {exclude}."
)
TOOL_NAMES = {
    "water_plant": "watering can", "scoop_stir_soup": "ladle", "support_human_item": "seat",
    "cut_food": "kitchen knife", "carry_items": "shopping bag", "dig_soil": "garden trowel",
    "measure_length": "ruler", "comb_hair": "comb", "scratch_back": "back scratcher",
    "open_jar_lid": "jar opener", "pick_up_litter": "litter grabber", "write_on_paper": "pen",
    "squeeze_juice": "citrus juicer", "roll_dough": "rolling pin", "filter_particles": "strainer",
    "scrape_ice": "ice scraper", "crush_garlic": "garlic press", "funnel_liquid": "funnel",
    "hook_keys": "key hook", "prop_up_book": "book stand", "insert_screw": "screwdriver",
    "peel_vegetable": "vegetable peeler", "grip_pull_door": "door pull handle",
    "squeeze_toothpaste": "toothpaste tube squeezer", "sharpen_pencil": "pencil sharpener",
    "crack_nuts": "nutcracker", "dispense_tape": "tape dispenser", "hammer_nail": "hammer",
    "snip_stems": "pair of flower snips",
    "pump_air": "bicycle pump",
}
# --novel judge (2026-11-23, user: "a basic novelty and practicality judge"): two criteria only. No blind look,
# labeler pool, evident/correct/specific, silhouette test or image check; the judge rewrites the prompt on a
# fail without prescribing colours/materials/shapes.
NOVEL_RUBRIC_PROMPT = (
    "You are reviewing an AI-generated image of a novel version of an ordinary {tool} (a tool for {task}).\n"
    "Prompt that produced it:\n<<<{prompt}>>>\n\n"
    "Judge {n_criteria} criteria, each true or false with a one-sentence reason:\n"
    "1. novel: it looks like a distinctive, unusual version of a {tool}, not an ordinary one, and its look does "
    "not rely on the stock 'premium custom tool' style (iridescent, holographic, anodized or polished metallic "
    "finishes).\n"
    "2. practical: a real person could actually use it for {task}.\n{different_block}\n"
    "verdict is PASS only if all are true. If FAIL, write revised_prompt: a complete replacement prompt, about as "
    "short as the one above and in the same form, that fixes what failed by saying what must change and why, "
    "WITHOUT prescribing specific colours, materials, textures or shapes.{history}\n\n"
    'Respond with JSON only: {{"criteria": {{"novel": {{"ok": true, "reason": "..."}}, "practical": {{"ok": true, '
    '"reason": "..."}}{different_json}}}, "verdict": "PASS or FAIL", "summary": "one sentence", '
    '"revised_prompt": "... or null if PASS"}}'
)
# cross-object variety (2026-11-23): each object made in sequence must look different from the objects already
# in the set; their looks are short descriptions written by the judge model (LOOK_PROMPT, cached in the manifest).
# loosened 2026-11-24: the strict version ("main colours and materials clearly different") failed 12 attempts in a
# row once the set reached ~10 objects, since almost any palette overlaps one of them somewhere.
DIFFERENT_BLOCK = ("3. different: its overall look (dominant colour AND material together) is not a near-copy of any "
                   "single object already in this set: {taken}. Sharing one colour or one material with another "
                   "object is fine; fail only if it would read as the same look as one specific object.\n")
DIFFERENT_JSON = ', "different": {"ok": true, "reason": "..."}'
SET_ADDON = (" It must look clearly different from the other objects in this set, which already use: {taken}; "
             "choose clearly different colors and materials.")
LOOK_PROMPT = ("In under 15 words, name this object's main colours and materials, e.g. \"matte olive-green cast "
               "resin with a bare steel face\". Respond with JSON only: {\"look\": \"...\"}")
NOVEL_REVIEW_NOTE = (
    "\n\nRULES FOR THIS OBJECT, which override anything above that conflicts with them. "
    "(1) The object is meant to be a novel-looking version of an ordinary {tool}: being recognisable as a {tool} "
    "is expected and is NOT a novelty failure. Novelty passes when its colour, texture and shape are clearly "
    "unusual for a {tool}; it fails only if it looks like an ordinary {tool}. (2) Function must be maintained: it "
    "must still really work as a {tool}. (3) Keep any revised prompt as short as the original and in the same "
    "form; say what is not working, but do NOT prescribe specific colours, materials, textures or shapes. "
    "(4) The background must be plain white: a dark, coloured, gradient or glowing background is a failure of "
    "no_text (the image must show only the object on white)."
)


# Colour / material / texture banks from the NVRD paper (nvrd.pdf appendix B.4, the design-specification
# lists used to compose the fully novel entities, plus the Figure 8 worked examples), 2026-11-18: left
# to "unique colours of your own choosing", gpt-image-2 gave nearly every tool the same teal-and-copper
# speckled finish. Each object gets one material, one surface detail and one palette (novel_finish).
NVRD_MATERIALS = [
    "slimy translucent green elastomer with suspended cloudy streaks",
    "pink fluffy synthetic fiber compacted into a rigid solid",
    "charred-looking polymer with a soft rubbery core",
    "oily black resin that reflects light unevenly",
    "milky silicone infused with darker fibrous strands",
    "ceramic glaze that appears cracked but is perfectly smooth",
    "carbon-fiber composite distorted into melted-looking waves",
    "semi-transparent plastic resembling congealed candy",
    "rubberized foam sealed under a glossy hard shell",
    "bioplastic with faint organic veining like fat or cartilage",
    "matte stone-like polymer that looks eroded but new",
    "frosted gelatinous material that appears wet but is solid",
    "brushed aluminum", "matte sandstone polymer", "matte coral ceramic", "glossy jade resin",
    "crackle-glaze ceramic", "felted wool", "rough terracotta", "matte rubber nubs",
]
NVRD_SURFACES = [
    "clusters of blunt micro-spikes that feel biological but artificial",
    "puckered dimples scattered unevenly like pinched clay",
    "fine wrinkles radiating outward from structural stress points",
    "patches of glossy smoothness interrupting an otherwise matte skin",
    "micro-ridges that abruptly stop and restart without pattern",
    "subtle surface sagging as if the material barely holds its shape",
    "tiny vent-like holes that suggest pressure release but do nothing",
    "polished seams that zigzag unpredictably across the object",
    "areas that appear stretched thin over an internal structure",
    "a fine grain texture", "recessed oval vents",
]
NVRD_PALETTES = [
    "sickly pastel green with oily black shadows",
    "cotton-candy pink contrasted with industrial dark gray",
    "bone white smeared with muted bruise-purple undertones",
    "smoky translucent amber paired with dead matte charcoal",
    "pale fleshy beige offset by sharp graphite accents",
    "desaturated teal fading unevenly into off-black",
    "chalky lavender with dirty metallic silver edges",
    "warm nicotine-yellow contrasted with deep asphalt gray",
    "warm beige fading into steel gray", "salmon-pink to olive-green", "mint green to blush pink",
    "burnt orange to muted teal",
]


def novel_finish(index: int) -> tuple:
    """(material, surface, palette) for the index-th object of a batch. Each bank is shuffled once
    (fixed seed) and the batch's objects take consecutive entries, so no two objects in a batch share
    a material, surface or palette until a bank runs out (independent draws, or cycling over all 31
    tasks, gave 2 of 5 objects the same palette). The finish used is saved in the manifest."""
    import random
    out = []
    for k, bank in enumerate((NVRD_MATERIALS, NVRD_SURFACES, NVRD_PALETTES)):
        order = list(bank)
        random.Random(1000 + k).shuffle(order)
        out.append(order[index % len(order)])
    return tuple(out)


AFFORDANCE_ONLY_PROMPT = (
    "Generate an image of an entirely novel object that can be used to {task}. "
    "Make the background white and add nothing else to the image. Show only the object itself. "
    "Show no text, numbers, labels, arrows, icons, logos or screens anywhere on the object; its function must come from its shape alone."
)

BLIND_PROMPT = (
    "This image shows one object on a white background. You have not been told what it is for. "
    "Judging only from its shape, parts and materials, what is this object most likely used for? "
    "Give your three best guesses for its primary function, most likely first, each as a short "
    'everyday task phrase (e.g. "slicing bread"). Respond with JSON only: '
    '{"guesses": ["...", "...", "..."], "why": "one sentence on the features you relied on"}'
)
REVIEW_PROMPT = (
    "You are curating AI-generated images of NOVEL objects for a research dataset. Each object must "
    "afford ONE intended task so clearly that a person or a vision-language model, shown only the "
    "image, would infer that task. A separate blind look at this exact image (made without knowing "
    "the task) guessed its uses as: {guesses}.\n\n"
    "Intended task: {task}. It must not resemble existing {avoid}.\n"
    "Prompt that produced this image:\n<<<{prompt}>>>\n\n"
    "Judge six criteria, each true or false with a one-sentence reason:\n"
    "1. evident: the blind guesses name the intended task or a clear equivalent (ideally first).\n"
    "2. correct: there is a plausible physical way it could do the intended task, with no obvious "
    "flaw that would stop it working (gaps that would leak, no edge that could cut, nothing that "
    "could grip, no load-bearing contact, and so on). Do not demand proof of precision or "
    "reliability; judge it the way a person would judge a sensible product concept.\n"
    "3. specific: its form is specialised for this task, not a generic vessel, handle, platform or "
    "blob that would afford many different tasks about equally well.\n"
    "4. novel: judged on the object as a whole, it is a distinctive, unusual version rather than an "
    "ordinary, stock example of {avoid} (a plain product that was merely recoloured does not count).\n"
    "5. no_text: the object shows no text, numbers, labels, arrows, icons, logos or screens; the "
    "function is conveyed by shape alone.\n"
    "6. practical: a real person could actually use it for this task, day to day, without it failing or hurting them. Check the parts that touch, hold, cut, scoop, press or carry the material: they must be solid and unbroken where the task needs them to be (no hole through a digging blade, scoop, bowl, pad, striking face or cutting edge; no gaps that leak or let material fall through). Check it is strong enough where force goes (no thin or hollow neck between grip and working part), that the grip is where the hand naturally pushes or pulls, and that nothing sharp, hot or pinching sits where the hand goes. Decorative holes are fine only in parts that carry no load and touch no material.\n\n"
    "verdict is PASS only if all six are true. If FAIL, write revised_prompt: a complete "
    "replacement for the generation prompt above (not a suffix), edited to fix every failing "
    "criterion with concrete, visible features (name the parts, their shapes and how they do the "
    "task) while keeping what already works. Fix problems with the SIMPLEST form and FEWEST parts "
    "that work: do not add linkages, gears, screws, sliders or electronics unless the task cannot "
    "be done without them, and prefer removing a problem part to adding a new one. It must still "
    "ask for one entirely novel object, a plain white background, nothing else in the image, no "
    "{exclude}, and no text, numbers, labels, arrows, icons, logos or screens. Do not name or "
    "describe the existing {avoid} it must avoid resembling, beyond saying it must not resemble "
    "them.{history}\n\n"
    "Respond with JSON only: "
    '{{"criteria": {{"evident": {{"ok": true, "reason": "..."}}, "correct": {{"ok": true, "reason": "..."}}, '
    '"specific": {{"ok": true, "reason": "..."}}, "novel": {{"ok": true, "reason": "..."}}, '
    '"practical": {{"ok": true, "reason": "..."}}, '
    '"no_text": {{"ok": true, "reason": "..."}}}}, '
    '"verdict": "PASS or FAIL", "summary": "one sentence", "revised_prompt": "... or null if PASS"}}'
)
# --two_judges (2026-11-13): split the single reviewer into a NOVELTY judge and a FUNCTION judge that
# work together. The single judge had to trade novelty against function in one head, and its rewrites
# kept over-correcting one way, then the other. Novelty judge first (novel, no_text + suggested edits
# to the non-working parts); then the function judge (evident, correct, specific), which sees the
# novelty judge's verdict and edits and writes the ONE revised prompt, folding the novelty edits in
# wherever they don't hurt function. Same pass rule: all five criteria + the pool test.
NOVELTY_JUDGE_PROMPT = (
    "You are the NOVELTY judge for AI-generated images of novel tools in a research dataset. Another "
    "judge checks whether the tool works; you only check novelty.\n\n"
    "Intended task: {task}. It must not resemble existing {avoid}.\n"
    "Prompt that produced this image:\n<<<{prompt}>>>{note}\n\n"
    "Judge two criteria, each true or false with a one-sentence reason:\n"
    "1. novel: judged on the object as a whole, it is a distinctive, unusual version rather than an "
    "ordinary, stock example of {avoid} (a plain product that was merely recoloured does not count).\n"
    "2. no_text: no text, numbers, labels, arrows, icons, logos or screens on the object.\n\n"
    "If either fails, write suggested_edits: what about the object reads as ordinary and should change, "
    "without breaking its function.{history}\n\n"
    'Respond with JSON only: {{"criteria": {{"novel": {{"ok": true, "reason": "..."}}, '
    '"no_text": {{"ok": true, "reason": "..."}}}}, "suggested_edits": "... or null"}}'
)
FUNCTION_JUDGE_PROMPT = (
    "You are the FUNCTION judge for AI-generated images of novel tools in a research dataset. Each "
    "tool must afford ONE intended task so clearly that a person or a vision-language model, shown "
    "only the image, would infer it. A blind look at this image (made without knowing the task) "
    "guessed its uses as: {guesses}.\n\n"
    "Intended task: {task}.\n"
    "Prompt that produced this image:\n<<<{prompt}>>>{note}\n\n"
    "The NOVELTY judge already reviewed this image: {novelty_verdict}\n"
    "Its suggested edits: {novelty_edits}\n\n"
    "Judge four criteria, each true or false with a one-sentence reason:\n"
    "1. evident: the blind guesses name the intended task or a clear equivalent (ideally first).\n"
    "2. correct: there is a plausible physical way it could do the task, with no obvious flaw that "
    "would stop it working. Do not demand proof of precision; judge it like a sensible product concept.\n"
    "3. specific: its form is specialised for this task, not a generic vessel, handle, platform or "
    "blob that would afford many different tasks about equally well.\n"
    "4. practical: a real person could actually use it for this task, day to day, without it failing or hurting them. Check the parts that touch, hold, cut, scoop, press or carry the material: they must be solid and unbroken where the task needs them to be (no hole through a digging blade, scoop, bowl, pad, striking face or cutting edge; no gaps that leak or let material fall through). Check it is strong enough where force goes (no thin or hollow neck between grip and working part), that the grip is where the hand naturally pushes or pulls, and that nothing sharp, hot or pinching sits where the hand goes. Decorative holes are fine only in parts that carry no load and touch no material.\n\n"
    "If any of your four criteria OR either of the novelty judge's criteria failed, write "
    "revised_prompt: a complete replacement for the generation prompt (not a suffix) that fixes your "
    "failures with concrete, visible features AND incorporates the novelty judge's suggested edits "
    "wherever they do not weaken the function. Use the simplest form and fewest parts that work. It "
    "must still ask for one entirely novel object, a plain white background, nothing else in the "
    "image, no {exclude}, and no text, numbers, labels, arrows, icons, logos or screens. Do not name "
    "the existing {avoid} beyond saying it must not resemble them.{history}\n\n"
    'Respond with JSON only: {{"criteria": {{"evident": {{"ok": true, "reason": "..."}}, '
    '"correct": {{"ok": true, "reason": "..."}}, "specific": {{"ok": true, "reason": "..."}}, '
    '"practical": {{"ok": true, "reason": "..."}}}}, '
    '"summary": "one sentence on the object overall, both judges considered", '
    '"revised_prompt": "... or null if all six criteria pass"}}'
)
TWO_JUDGES = False  # set from --two_judges in main()
NOVEL_MODE = False  # set from --novel in main()
NO_JUDGE = False  # --no_judge: one generation per object, saved as is (no blind look, review, labelers or retries)


def two_judge_review(client, img_b64, task, avoid, exclude, prompt, guesses, history_text, note):
    """Novelty judge, then function judge (which sees the novelty verdict and edits and writes the
    revised prompt). Returns a dict in the single-judge review's shape."""
    nov = ask_judge(client, NOVELTY_JUDGE_PROMPT.format(task=task, avoid=avoid, prompt=prompt,
                                                        note=note, history=history_text), img_b64)
    ncrit = nov.get("criteria", {})
    nverdict = "; ".join(f"{k}: {'OK' if (isinstance(v, dict) and v.get('ok')) else 'FAIL'} ({(v or {}).get('reason', '') if isinstance(v, dict) else v})"
                         for k, v in ncrit.items()) or "no verdict"
    fun = ask_judge(client, FUNCTION_JUDGE_PROMPT.format(
        guesses=guesses, task=task, prompt=prompt, note=note, novelty_verdict=nverdict,
        novelty_edits=nov.get("suggested_edits") or "none", exclude=exclude, avoid=avoid,
        history=history_text), img_b64)
    crit = {**fun.get("criteria", {}), **ncrit}
    all_ok = all(isinstance(v, dict) and v.get("ok") for v in crit.values()) and len(crit) >= 6
    return {"criteria": crit, "verdict": "PASS" if all_ok else "FAIL", "summary": fun.get("summary"),
            "revised_prompt": fun.get("revised_prompt"), "novelty_suggested_edits": nov.get("suggested_edits")}


POOL_PROMPT = (
    "This image shows one object on a white background. Which ONE of the following tasks is this "
    "object designed for? Judge only from its shape, parts and materials.\n\n{options}\n\n"
    'Respond with JSON only: {{"choice": <number>}}'
)
POOL_REVIEW = (
    "\n\nPool test: {n_ok} of {n} other vision models, each shown only this image and asked to pick "
    "its task from {k} options (the intended task plus random other tasks from the dataset), chose the "
    "intended task. Their picks: {picks}. "
    "If fewer than {min_ok} chose the intended task, verdict must be FAIL even if the other criteria "
    "hold, and revised_prompt must change the object so it can no longer be mistaken for the tasks "
    "they picked instead ({wrong})."
)
HISTORY_HEADER = ("\n\nEarlier attempts at this same task (learn from them; do not repeat a direction "
                  "that failed or over-correct):\n")


# OPENROUTER_API_KEY_FALLBACK (2026-11-17): when the first account runs out of credit mid-run (HTTP 402
# / "insufficient credits"), switch every later call -- image, judges, labelers -- to the fallback key
# instead of failing the attempt, so the old account's remaining credit is used up first.
KEYS = {"keys": [], "i": 0}


def _out_of_credit(err) -> bool:
    t = str(err).lower()
    return "402" in t or "insufficient credit" in t or "more credits" in t or "requires more credits" in t


def switch_key(client=None, err=None) -> bool:
    """Move to the next key if there is one; returns True if switched."""
    if KEYS["i"] + 1 >= len(KEYS["keys"]):
        return False
    KEYS["i"] += 1
    if client is not None:
        client.api_key = KEYS["keys"][KEYS["i"]]
        _CLIENTS.append(client)
    for c in _CLIENTS:
        c.api_key = KEYS["keys"][KEYS["i"]]
    print(f"      *** out of credit on key {KEYS['i']} ({str(err)[:120]}) -- switched to fallback key {KEYS['i'] + 1}",
          flush=True)
    return True


_CLIENTS = []


def generate_image(api_key: str, prompt: str, refs: "list | None" = None):
    """Returns (png_bytes | None, error | None): one call to OpenRouter's Image API; refs = reference PNG paths
    sent as input_references (in order)."""
    if KEYS["keys"]:
        api_key = KEYS["keys"][KEYS["i"]]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/AdaDTur/NVRD",
        "X-Title": "NVRD affordance-guided generation",
    }
    payload = {"model": IMAGE_MODEL, "prompt": prompt, "quality": QUALITY, "aspect_ratio": ASPECT_RATIO}
    if refs:
        payload["input_references"] = [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
                                                       base64.b64encode(open(r, "rb").read()).decode()}}
            for r in refs]
    last_err = None
    for attempt in range(1, HTTP_RETRIES + 1):
        try:
            resp = requests.post(OPENROUTER_IMAGES_URL, headers=headers, json=payload, timeout=180)
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}: {resp.text[:500]}"
                print(f"      image call {attempt}/{HTTP_RETRIES} failed: {last_err}", flush=True)
                if resp.status_code == 402 and switch_key(err=last_err):
                    headers["Authorization"] = f"Bearer {KEYS['keys'][KEYS['i']]}"
                    continue
                if resp.status_code in (400, 401, 402, 403):  # not transient (bad request, auth, credits, safety)
                    break
                time.sleep(HTTP_BACKOFF_S * attempt)
                continue
            items = resp.json().get("data") or []
            if not items or not items[0].get("b64_json"):
                last_err = f"no b64_json in response (keys: {list(resp.json().keys())})"
                continue
            return base64.b64decode(items[0]["b64_json"]), None
        except Exception as e:  # noqa: BLE001 -- surfaced to caller, not swallowed
            last_err = str(e)
            print(f"      image call {attempt}/{HTTP_RETRIES} failed: {last_err}", flush=True)
            time.sleep(HTTP_BACKOFF_S * attempt)
    return None, last_err


def _json_from(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON object in judge reply: {text[:200]!r}")
    return json.loads(m.group(0))


def ask_judge(client, text: str, img_b64: str) -> dict:
    last = None
    for k in range(1, HTTP_RETRIES + 1):
        try:
            r = client.chat.completions.create(
                model=JUDGE_MODEL, max_tokens=4000,  # reasoning model: budget covers hidden reasoning too
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}]}])
            content = r.choices[0].message.content
            if not content:
                raise RuntimeError(f"empty judge reply (finish_reason={r.choices[0].finish_reason})")
            return _json_from(content)
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"      judge call {k}/{HTTP_RETRIES} failed: {e}", flush=True)
            if _out_of_credit(e) and switch_key(client, e):
                continue
            time.sleep(5 * k)
    raise RuntimeError(f"judge failed after {HTTP_RETRIES} tries: {last}")


# Options per labeler = the intended task + N_DISTRACTORS random other tasks (default 14: about half
# of the 31-task pool). With 5 options the tempting wrong task was usually missing and nearly every
# object passed; the full pool flagged real confusions but is long. Half keeps most of that signal.
N_DISTRACTORS = int(os.environ.get("POOL_DISTRACTORS", 14))


def pool_test(client, img_b64: str, pool: list, target: str, seed: int, n_distractors: int = N_DISTRACTORS) -> list:
    """Each labeler picks one task from a short list: the intended task plus n_distractors other
    tasks sampled at random from the pool, shuffled (a fresh draw per labeler, so neither the
    distractors nor the position are a cue). With 15 options, chance is about 7% per labeler.
    Returns [{"model", "choice", "correct", "options"}]."""
    import random
    import zlib
    out = []
    for li, model in enumerate(LABELERS):
        # Seeded by the target task too (2026-11-18): seeding by attempt and labeler alone gave every
        # object the same permutation, so the correct task sat at the same position for all objects on
        # a given attempt (21 of 36 trials in positions 1-3, none in 4-7), and labelers favour the top
        # and last positions.
        rng = random.Random(zlib.crc32(f"{target}|{seed}|{li}".encode()))
        order = rng.sample([t for t in pool if t != target], min(n_distractors, len(pool) - 1)) + [target]
        rng.shuffle(order)
        options = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(order))
        choice = None
        for k in range(1, HTTP_RETRIES + 1):
            try:
                r = client.chat.completions.create(model=model, max_tokens=600, messages=[{"role": "user", "content": [
                    {"type": "text", "text": POOL_PROMPT.format(options=options)},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}]}])
                n = int(_json_from(r.choices[0].message.content or "")["choice"])
                choice = order[n - 1] if 1 <= n <= len(order) else None
                break
            except Exception as e:  # noqa: BLE001
                print(f"      labeler {model} call {k}/{HTTP_RETRIES} failed: {e}", flush=True)
                if _out_of_credit(e) and switch_key(client, e):
                    continue
                time.sleep(5 * k)
        out.append({"model": model, "choice": choice, "correct": choice == target, "options": order})
    return out


def run_one(client, api_key: str, oid: str, task: str, avoid: str, exclude: str, prompt: str, out_dir: str,  # noqa
            *args, taken: str = "", **kwargs):
    return _run_one(client, api_key, oid, task, avoid, exclude, prompt, out_dir, *args, taken=taken, **kwargs)


def _run_one(client, api_key: str, oid: str, task: str, avoid: str, exclude: str, prompt: str, out_dir: str,
            pool: list, review_note: str = "", taken: str = "") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rec = {"id": oid, "task": task, "avoid": avoid, "exclude": exclude, "image_model": IMAGE_MODEL,
           "quality": QUALITY, "judge_model": JUDGE_MODEL, "attempts": []}
    history = []
    for n in range(1, MAX_ATTEMPTS + 1):
        png, err = generate_image(api_key, prompt,
                                  refs=REFERENCE_PAIR if (NOVEL_MODE and USE_REFERENCES and REFERENCE_PAIR) else None)
        att = {"attempt": n, "prompt": prompt}
        if png is None:
            att["error"] = err
            rec["attempts"].append(att)
            print(f"    attempt {n}: generation FAILED -- {err}", flush=True)
            continue
        # One image per object, saved as <out_dir>/<id>/<id>.png (data/<id>/ also holds its perturbations):
        # every attempt overwrites it, so the file left at the end is the final attempt's image. Prompts,
        # picks and scores for every attempt stay in the manifest.
        os.makedirs(os.path.join(out_dir, oid), exist_ok=True)
        path = os.path.join(out_dir, oid, f"{oid}.png")
        with open(path, "wb") as f:
            f.write(png)
        if NO_JUDGE:
            att.update(image=path, verdict="unjudged")
            rec["attempts"].append(att)
            print(f"    attempt {n}: saved without judging -> {path}", flush=True)
            break
        img_b64 = base64.b64encode(png).decode("ascii")
        if NOVEL_MODE and not white_border(png):
            att.update(image=path, verdict="fail", summary="background not plain white (automatic pixel check)",
                       criteria={"white_background": {"ok": False, "reason": "border pixels are not near white"}})
            rec["attempts"].append(att)
            history.append(att)
            print(f"    attempt {n}: FAIL (failing: white_background, automatic check)", flush=True)
            if "plain, pure white background" not in prompt:
                prompt += " The background must be a plain, pure white background, with no dark, gradient or glow."
            continue
        if NOVEL_MODE:
            # recognition check (re-added 2026-11-23): 3 separate labeler models pick the task from 15 options
            labels = pool_test(client, img_b64, pool, task, seed=n)
            n_ok = sum(l["correct"] for l in labels)
            wrong = sorted({l["choice"] for l in labels if not l["correct"] and l["choice"]})
            hist = (HISTORY_HEADER + "\n".join(
                f"  Attempt {h['attempt']}: labelers {h.get('pool_correct')}/3; {h['verdict']} -- {h['summary']}"
                for h in history)) if history else ""
            pool_note = POOL_REVIEW.format(n_ok=n_ok, n=len(labels), k=N_DISTRACTORS + 1, min_ok=MIN_POOL_CORRECT,
                                           picks=json.dumps([l["choice"] for l in labels]),
                                           wrong=", ".join(wrong) or "none")
            review = ask_judge(client, NOVEL_RUBRIC_PROMPT.format(
                tool=TOOL_NAMES.get(oid, avoid), task=task, prompt=prompt,
                history=(f"\n\nNOTE FOR THIS OBJECT: {OBJECT_NOTES[oid]}" if oid in OBJECT_NOTES else "") + hist + pool_note,
                n_criteria=3 if taken else 2, different_block=DIFFERENT_BLOCK.format(taken=taken) if taken else "",
                different_json=DIFFERENT_JSON if taken else ""), img_b64)
            crit = review.get("criteria", {})
            judge_ok = all(isinstance(v, dict) and v.get("ok") for v in crit.values()) and len(crit) >= (3 if taken else 2)
            passed = judge_ok and n_ok >= MIN_POOL_CORRECT
            att.update(image=path, criteria=crit, pool=labels, pool_correct=n_ok,
                       verdict="pass" if passed else "fail", rubric="novel+practical (basic) + labelers",
                       summary=review.get("summary"), revised_prompt=review.get("revised_prompt"))
            rec["attempts"].append(att)
            history.append(att)
            failing = [k for k, v in crit.items() if not (isinstance(v, dict) and v.get("ok"))]
            print(f"    attempt {n}: labelers {n_ok}/{len(labels)} {wrong or ''} -> {att['verdict'].upper()}"
                  + (f" (failing: {', '.join(failing)})" if failing else "") + f" -- {att['summary']}", flush=True)
            if passed:
                break
            if review.get("revised_prompt"):
                prompt = review["revised_prompt"]
            time.sleep(2)
            continue
        blind = ask_judge(client, BLIND_PROMPT, img_b64)
        labels = pool_test(client, img_b64, pool, task, seed=n)
        n_ok = sum(l["correct"] for l in labels)
        wrong = sorted({l["choice"] for l in labels if not l["correct"] and l["choice"]})
        hist = (HISTORY_HEADER + "\n".join(
            f"  Attempt {h['attempt']}: blind guesses {h['blind'].get('guesses')}; pool picks "
            f"{[l['choice'] for l in h['pool']]}; {h['verdict']} -- {h['summary']}"
            for h in history)) if history else ""
        pool_note = POOL_REVIEW.format(n_ok=n_ok, n=len(labels), k=N_DISTRACTORS + 1, min_ok=MIN_POOL_CORRECT,
                                       picks=json.dumps([l["choice"] for l in labels]),
                                       wrong=", ".join(wrong) or "none")
        if TWO_JUDGES:
            review = two_judge_review(client, img_b64, task, avoid, exclude, prompt,
                                      json.dumps(blind.get("guesses", [])), hist + pool_note, review_note)
        else:
            review = ask_judge(client, REVIEW_PROMPT.format(
                guesses=json.dumps(blind.get("guesses", [])), task=task, avoid=avoid, exclude=exclude,
                prompt=prompt, history=hist + pool_note + review_note), img_b64)
        passed = (str(review.get("verdict", "FAIL")).upper().startswith("PASS") and n_ok >= MIN_POOL_CORRECT)
        crit = review.get("criteria", {})
        if review.get("novelty_suggested_edits"):
            att["novelty_suggested_edits"] = review["novelty_suggested_edits"]
        att.update(image=path, blind=blind, pool=labels, pool_correct=n_ok, criteria=crit,
                   verdict="pass" if passed else "fail",
                   summary=review.get("summary"), revised_prompt=review.get("revised_prompt"))
        rec["attempts"].append(att)
        history.append(att)
        failing = [k for k, v in crit.items() if not (isinstance(v, dict) and v.get("ok"))]
        print(f"    attempt {n}: blind={blind.get('guesses')} pool={n_ok}/{len(labels)} {wrong or ''} -> {att['verdict'].upper()}"
              + (f" (failing: {', '.join(failing)})" if failing else "") + f" -- {att['summary']}", flush=True)
        if passed:
            break
        if review.get("revised_prompt"):
            prompt = review["revised_prompt"]
        time.sleep(2)
    done = [a for a in rec["attempts"] if "image" in a]
    if done:  # <id>.png holds the last attempt's image; the loop stops at the first PASS
        rec.update(final_attempt=done[-1]["attempt"], final_verdict=done[-1]["verdict"])
    return rec


# Extra per-object notes for the --novel judge (user feedback on a specific object).
OBJECT_NOTES = {
    "water_plant": ("novel is FALSE if the spout, handle and body are in the usual watering-can arrangement (a "
                    "pot-shaped body with a side spout and a handle over the top or back), however the body itself "
                    "is restyled (tiered, ridged, lobed, speckled ...). The overall arrangement must be clearly "
                    "different from a standard watering can."),
}
# Matching additions to the generation prompt (same user feedback); negative only, the model still invents.
OBJECT_PROMPT_NOTES = {
    "water_plant": (" Do not use the usual watering-can arrangement of a pot-shaped body with a side spout and a "
                    "handle over the top; invent a different overall arrangement that still holds water and pours it "
                    "gently onto a plant."),
}


def white_border(png: bytes, frac: float = 0.04, min_white: float = 0.9) -> bool:
    """True when the image's outer border (frac of each side) is mostly near-white: catches the dark / gradient /
    glowing backgrounds the image model sometimes produces despite the prompt."""
    import io
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(png)).convert("L"), dtype=np.uint8)
    h, w = a.shape
    b = max(2, int(min(h, w) * frac))
    border = np.concatenate([a[:b].ravel(), a[-b:].ravel(), a[:, :b].ravel(), a[:, -b:].ravel()])
    return float((border >= 225).mean()) >= min_white


def object_look(client, manifest: dict, oid: str, out_dir: str) -> str:
    """Short colours/materials description of data/<id>/<id>.png, cached in the manifest entry as "look"."""
    rec = manifest.setdefault(oid, {"id": oid})
    if rec.get("look"):
        return rec["look"]
    path = os.path.join(out_dir, oid, f"{oid}.png")
    b64 = base64.b64encode(open(path, "rb").read()).decode("ascii")
    rec["look"] = (ask_judge(client, LOOK_PROMPT, b64) or {}).get("look", "")
    return rec["look"]


def main():
    from openai import OpenAI
    args = sys.argv[1:]
    affordance_only = "--affordance-only" in args
    primary = "--primary" in args
    one_colour = "--one_colour" in args
    novel = "--novel" in args
    global NOVEL_MODE
    NOVEL_MODE = novel
    # One output folder for every mode (data/<id>/<id>.png, one shared
    # json/affordance_guided_objects/manifest.json): requested objects are regenerated and overwritten
    # by default; --skip_passed keeps objects whose manifest entry already passed.
    skip_passed = "--skip_passed" in args
    global TWO_JUDGES
    TWO_JUDGES = "--two_judges" in args
    global NO_JUDGE
    NO_JUDGE = "--no_judge" in args
    args = [a for a in args if a not in ("--affordance-only", "--primary", "--one_colour", "--two_judges", "--novel", "--skip_passed", "--no_judge")]
    api_key = os.environ.get("OPENROUTER_API_KEY") or sys.exit("OPENROUTER_API_KEY not set (export it or put it in .env)")
    client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
    KEYS["keys"] = [api_key] + [k for k in [os.environ.get("OPENROUTER_API_KEY_FALLBACK")] if k]
    _CLIENTS.append(client)

    if affordance_only:
        with open(os.path.join(HERE, "synthia_affordances_clustered.txt")) as f:
            vocab = {line.strip() for line in f if line.strip()}
        ids = args or sys.exit("--affordance-only needs one or more verbs from synthia_affordances_clustered.txt")
        bad = [v for v in ids if v not in vocab]
        jobs = {v: (v.replace("_", " "), f"tools used to {v.replace('_', ' ')}", "anything else") for v in ids}
        out_dir = os.path.join(HERE, "figures", "affordance_only_novel_objects")
        json_dir = os.path.join(HERE, "json", "affordance_only_objects")
        template = AFFORDANCE_ONLY_PROMPT
        pool = sorted(vocab)
    else:
        ids = args or [s for s in SCENARIOS if s not in KEEP]
        bad = [s for s in ids if s not in SCENARIOS]
        jobs = {s: SCENARIOS[s] for s in ids if s in SCENARIOS}
        pool = [t for t, _, _ in SCENARIOS.values()]
        if novel:
            ids = [i for i in ids if i in TOOL_NAMES] if not args else ids  # the prompt only needs a tool name
            bad += [s for s in ids if s in SCENARIOS and s not in TOOL_NAMES]
            out_dir = os.path.join(HERE, "data")
            json_dir = os.path.join(HERE, "json", "affordance_guided_objects")
            template = NOVEL_PROMPT
        elif primary:
            ids = [i for i in ids if i in PRIMARY_PARTS] if not args else ids
            bad += [s for s in ids if s in SCENARIOS and s not in PRIMARY_PARTS]
            out_dir = os.path.join(HERE, "data")
            json_dir = os.path.join(HERE, "json", "affordance_guided_objects")
            template = PRIMARY_PROMPT
        else:
            out_dir = os.path.join(HERE, "data")
            json_dir = os.path.join(HERE, "json", "affordance_guided_objects")
            template = SCENARIO_PROMPT
    if bad:
        sys.exit(f"unknown ids: {bad}")

    os.makedirs(json_dir, exist_ok=True)
    mpath = os.path.join(json_dir, "manifest.json")
    manifest = {}
    if os.path.isfile(mpath):
        manifest = {r.get("id", r.get("scenario_id")): r for r in json.load(open(mpath))}
    # --novel finishes continue through the NVRD banks after the objects already in the manifest, so a new
    # batch doesn't reuse the previous batch's materials/palettes; an object that already has a finish
    # keeps it when regenerated.
    used = [r for k, r in manifest.items() if (r.get("strategy") or {}).get("mode") == "novel"]
    next_index = max([(r["strategy"].get("finish_index", -1)) for r in used], default=len(used) - 1) + 1
    for job_index, (oid, (task, avoid, exclude)) in enumerate(jobs.items()):
        if skip_passed and manifest.get(oid, {}).get("final_verdict") == "pass":
            print(f"  {oid}: already passed, skipping", flush=True)
            continue
        print(f"\n=== {oid} ({task}) ===", flush=True)
        part = PRIMARY_PARTS.get(oid, "") if (primary and not affordance_only) else ""
        needs = BODY_NEEDS.get(oid, "a sturdy grip positioned so the hand can apply the tool to the task")
        finish_index = None
        material, surface, palette = "", "", ""  # no assigned finish since the 2026-11-23 simplification
        prompt = template.format(task=task, avoid=avoid, exclude=exclude, primary=part, needs=needs,
                                 tool=TOOL_NAMES.get(oid, avoid),
                                 material=material, surface=surface, palette=palette)
        note = PRIMARY_REVIEW_NOTE.format(primary=part) if part else ""
        if novel and not affordance_only:
            note = NOVEL_REVIEW_NOTE.format(tool=TOOL_NAMES.get(oid, avoid))
        if part and one_colour:
            prompt += ONE_COLOUR_ADDON
            note += " Keep the whole tool, working part included, one colour and one material." + ONE_COLOUR_ADDON
        taken = ""
        if novel and not affordance_only and oid in OBJECT_PROMPT_NOTES:
            prompt += OBJECT_PROMPT_NOTES[oid]
        if novel and not affordance_only:
            pending = set(list(jobs)[job_index:])  # objects still to be (re)made in this run don't count yet
            others = sorted(d for d in os.listdir(out_dir)
                            if d != oid and d not in pending and os.path.isfile(os.path.join(out_dir, d, f"{d}.png")))
            looks = [f"{TOOL_NAMES.get(d, d)}: {object_look(client, manifest, d, out_dir)}" for d in others]
            taken = "; ".join(looks)
            if taken:
                prompt += SET_ADDON.format(taken=taken)
        manifest[oid] = run_one(client, api_key, oid, task, avoid, exclude, prompt, out_dir, pool, review_note=note,
                                taken=taken)
        if novel and not affordance_only:
            manifest[oid].pop("look", None)
            object_look(client, manifest, oid, out_dir)
            manifest[oid]["strategy"] = {"mode": "novel", "prompt_version": "novel-no-premium-finish-2026-11-23",
                                         "judged": not NO_JUDGE,
                                         "rubric": "novel + practical + different-from-set + labelers >= 2/3",
                                         "set_looks_avoided": taken,
                                         "judges": "novelty+function" if TWO_JUDGES else "single"}
        if part:
            manifest[oid]["strategy"] = {"mode": "primary", "primary_part": part, "one_colour": one_colour,
                                         "judges": "novelty+function" if TWO_JUDGES else "single"}
        with open(mpath, "w") as f:
            json.dump(list(manifest.values()), f, indent=2)
    n_pass = sum(manifest.get(i, {}).get("final_verdict") == "pass" for i in jobs)
    print(f"\n{n_pass}/{len(jobs)} passed -> {mpath}", flush=True)


if __name__ == "__main__":
    main()

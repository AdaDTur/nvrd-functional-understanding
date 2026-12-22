"""
Re-texture review meshes whose Hunyuan3D-Paint colours are wrong (2026-12-16, user: the canonical hammer's head came out
purple instead of silver; the canonical rolling pin got white text-like marks). The shape (visual.glb) is kept; only
the texture is redone, as several candidates:
  s<k>         delighting on (as before), multi-view diffusion seed k (HY_TEX_SEED, patched into third_party multiview_utils.py)
  nodelight_s<k>  the cut-out source image is used as is, without the delighting model (which can shift metal colours)
Candidates: embodied/assets/review_seeds/<name>/tex_<variant>/visual_textured.glb (+ delit.png, the image the painter
saw). Pick one by eye and copy it with `pick <name> <variant>` (backs up the current file to review_seeds/<name>/tex_previous/).

  generate <names...>   (venv_3d, ONE GPU)
  pick <name> <variant>
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
REVIEW = os.path.join(HERE, "assets", "review")
SEEDS_DIR = os.path.join(HERE, "assets", "review_seeds")
VARIANTS = [("s1", True, 1), ("s2", True, 2), ("nodelight_s0", False, 0), ("nodelight_s1", False, 1)]


def generate(names):
    import trimesh
    from PIL import Image
    import image_to_3d as i3d
    import mesh_qa as mq
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    paint.enable_model_cpu_offload()
    delight = paint.models["delight_model"]
    for n in names:
        mesh = trimesh.load(os.path.join(REVIEW, n, "visual.glb"), force="mesh")
        i3d.MASK_METHOD = "both"
        rgba = i3d.cut_out(Image.open(mq.source_image(n)).convert("RGB"))
        for var, use_delight, seed in VARIANTS:
            out = os.path.join(SEEDS_DIR, n, f"tex_{var}")
            os.makedirs(out, exist_ok=True)
            seen = []
            paint.models["delight_model"] = (lambda im: seen.append(delight(im)) or seen[-1]) if use_delight \
                else (lambda im: seen.append(im) or im)
            os.environ["HY_TEX_SEED"] = str(seed)  # read by the patched multiview_utils.py
            i3d.normalize(paint(mesh.copy(), image=rgba), 1.0).export(os.path.join(out, "visual_textured.glb"))
            seen[0].save(os.path.join(out, "delit.png"))
            print(f"{n} {var}: done", flush=True)
    paint.models["delight_model"] = delight


def pick(name, var):
    prev = os.path.join(SEEDS_DIR, name, "tex_previous")
    os.makedirs(prev, exist_ok=True)
    cur = os.path.join(REVIEW, name, "visual_textured.glb")
    if not os.path.isfile(os.path.join(prev, "visual_textured.glb")):
        shutil.copy2(cur, prev)
    shutil.copy2(os.path.join(SEEDS_DIR, name, f"tex_{var}", "visual_textured.glb"), cur)
    print(f"{name}: texture <- tex_{var}")


if __name__ == "__main__":
    if sys.argv[1] == "generate":
        generate(sys.argv[2:])
    else:
        pick(sys.argv[2], sys.argv[3])

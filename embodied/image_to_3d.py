"""
Novel-object image -> simulation-ready 3D asset, for the embodied tool-selection study.

Steps (5 = simulator conversion, e.g. objathor for AI2-THOR, is a separate later step):
  1. image      the object's PNG (already on a white background); background removed to RGBA
  2. image->3D  Hunyuan3D-2 shape model (untextured mesh; texture painting needs compiled CUDA
                extensions this machine can't build without nvcc)
  3. clean up   drop floaters/degenerate faces, cap face count (trimesh), put the object upright with its
                lowest point at y=0, centered, scaled so its longest side is --size_m metres
  4. collision  CoACD convex decomposition (rough is fine for selection-only tasks)
  6. check      turntable MP4 + 4-view contact sheet next to the source image, for a person to
                confirm the function-defining features (spouts, ports, teeth...) survived

Usage (from nvrd/, with venv_3d):
    PYOPENGL_PLATFORM=egl HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache \\
      venv_3d/bin/python embodied/image_to_3d.py <image.png> <object_id> --size_m 0.18
Outputs: embodied/assets/<object_id>/{visual.glb, collision/hull_*.obj, turntable.mp4,
         views.png, asset.json}
"""
import argparse
import json
import math
import os
import time

import numpy as np
import trimesh
from PIL import Image

HERE = os.path.dirname(os.path.realpath(__file__))


MASK_METHOD = "white"  # set from --mask in main()
DROP_SHADOW_MIN = None  # set from --drop_shadow in main(): also treat light, colourless pixels as background


def cut_out(img: Image.Image) -> Image.Image:
    """Step 1: object -> RGBA. Default "white": our generated images all sit on a plain white
    background, so near-white pixels are background. The learned remover (rembg/u2net, "--mask
    rembg") kept half of comb_hair's background semi-transparent, including the insides of its
    finger rings, and Hunyuan3D turned that haze into a solid slab attached to the tines."""
    if MASK_METHOD == "rembg":
        from hy3dgen.rembg import BackgroundRemover
        return BackgroundRemover()(img)
    if MASK_METHOD == "both":
        # 2026-12-12: keep a pixel only if BOTH masks call it object. The white-background mask keeps drop shadows
        # (they became floating slabs in 9 review meshes) and the colour-based shadow cut also removed metal and
        # grey objects; the learned remover drops shadows but leaves openings semi-transparent (haze -> solid
        # sheets, as on comb_hair). Their intersection drops both.
        from hy3dgen.rembg import BackgroundRemover
        white = np.asarray(cut_out_white(img).split()[3]).astype(float) / 255
        learned = np.asarray(BackgroundRemover()(img).convert("RGBA").split()[3]).astype(float) / 255
        alpha = (np.minimum(white, (learned > 0.5).astype(float)) * 255).astype(np.uint8)
        rgba = img.convert("RGBA")
        rgba.putalpha(Image.fromarray(alpha))
        return rgba
    return cut_out_white(img)


def cut_out_white(img: Image.Image) -> Image.Image:
    """The white-background mask (cut_out's default, see there)."""
    import numpy as np
    from scipy import ndimage
    arr = np.asarray(img.convert("RGB")).astype(np.int16)
    fg = (255 - arr).max(axis=2) > 18                      # not near-white
    if DROP_SHADOW_MIN is not None:
        # Drop shadows are light and colourless (grey): treat pixels that are near-neutral and at least
        # this bright as background too. Off by default: it would also cut a genuinely light-grey or
        # chrome object (the first comb_hair). The new comb_hair's shadow became a solid grey disc.
        # Relative saturation, not an absolute grey test: a contact shadow picks up a tint reflected
        # from the object (the green comb's was greenish), so it is not strictly neutral. Bright
        # highlights on the object also match, but they are enclosed and refilled below.
        mx = arr.max(axis=2).astype(float)
        sat = (mx - arr.min(axis=2)) / np.maximum(mx, 1)
        fg &= ~((sat < 0.22) & (mx >= DROP_SHADOW_MIN))
    fg = ndimage.binary_opening(fg, iterations=1)          # drop single-pixel speckle
    lab, n = ndimage.label(fg)
    if n:
        sizes = ndimage.sum(fg, lab, range(1, n + 1))
        fg = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.002 * fg.size))  # keep real parts only
    # Refill SMALL enclosed gaps (white specular highlights on shiny surfaces read as background)
    # but keep large ones open (comb_hair's finger rings are real holes, ~1-2% of the image each).
    holes = ndimage.binary_fill_holes(fg) & ~fg
    hl, hn = ndimage.label(holes)
    if hn:
        hs = ndimage.sum(holes, hl, range(1, hn + 1))
        # With --drop_shadow, long highlights on a glossy object are also cut and need refilling,
        # so the limit is larger (1%); real openings (the comb's handle loop is ~5%) stay open.
        limit = 0.01 if DROP_SHADOW_MIN is not None else 0.0015
        fg |= np.isin(hl, 1 + np.flatnonzero(hs < limit * fg.size))
    alpha = (ndimage.gaussian_filter(fg.astype(float), 0.7) * 255).clip(0, 255).astype(np.uint8)
    rgba = img.convert("RGBA")
    rgba.putalpha(Image.fromarray(alpha))
    return rgba


def reconstruct(image_path: str, seed: int):
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    img = Image.open(image_path).convert("RGB")
    rgba = cut_out(img)                                                 # step 1
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2")
    mesh = pipe(image=rgba, num_inference_steps=50, octree_resolution=380,
                generator=torch.manual_seed(seed), output_type="trimesh")[0]   # step 2
    return mesh, rgba


def clean(mesh: trimesh.Trimesh, max_faces: int = 40000, min_part_frac: float = 0.02) -> trimesh.Trimesh:
    """Step 3a, in trimesh instead of Hunyuan3D's pymeshlab postprocessors: pymeshlab's file I/O
    plugins need libOpenGL.so.0, which this machine lacks (every load failed with "Unknown format
    for load: ply"). Same three steps: drop floating fragments (< min_part_frac of the surface
    area), drop degenerate faces, decimate to max_faces."""
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        total = sum(p.area for p in parts)
        mesh = trimesh.util.concatenate([p for p in parts if p.area >= min_part_frac * total])
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
    return mesh


def paint_texture(mesh: trimesh.Trimesh, image_path: str) -> trimesh.Trimesh:
    """Optional step 2b: Hunyuan3D-Paint (turbo) textures the cleaned mesh from the source image,
    with CPU offload so it fits a 16 GB V100. Needs its compiled custom_rasterizer and
    mesh_processor extensions, which need nvcc to build."""
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    rgba = cut_out(Image.open(image_path).convert("RGB"))
    paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    paint.enable_model_cpu_offload()
    return paint(mesh, image=rgba)


def normalize(mesh: trimesh.Trimesh, size_m: float) -> trimesh.Trimesh:
    """Step 3b: Hunyuan3D outputs y-up; centre on x/z, rest the lowest point on y=0, scale so the
    longest bounding-box side is size_m metres."""
    mesh = mesh.copy()
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    mesh.apply_scale(size_m / float((hi - lo).max()))
    return mesh


def collision_hulls(mesh: trimesh.Trimesh, max_hulls: int) -> list:
    """Step 4: CoACD; threshold 0.08 is coarser than its default, plenty for pick/place."""
    import coacd
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.08,
                            max_convex_hull=max_hulls)
    return [trimesh.Trimesh(v, f) for v, f in parts]


def render_views(mesh: trimesh.Trimesh, n_frames: int, size: int = 512) -> list:
    """Step 6: orbit a camera around the object (slightly above it) with pyrender (EGL)."""
    import pyrender
    scene = pyrender.Scene(bg_color=[1, 1, 1, 1], ambient_light=[0.35, 0.35, 0.35])
    mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.50, 0.53, 0.58, 1.0],
                                             metallicFactor=0.1, roughnessFactor=0.6)
    textured = getattr(mesh.visual, "kind", None) == "texture"
    scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=True) if textured
              else pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=True))
    center = mesh.bounds.mean(axis=0)
    radius = float(np.linalg.norm(mesh.extents)) * 1.25
    cam = pyrender.PerspectiveCamera(yfov=math.radians(35))
    cam_node = scene.add(cam)
    light_node = scene.add(pyrender.DirectionalLight(intensity=2.2))
    r = pyrender.OffscreenRenderer(size, size)
    frames = []
    for i in range(n_frames):
        a = 2 * math.pi * i / n_frames
        eye = center + radius * np.array([math.sin(a), 0.35, math.cos(a)])
        pose = look_at(eye, center)
        scene.set_pose(cam_node, pose)
        scene.set_pose(light_node, pose)
        color, depth = r.render(scene)
        color = color.copy()
        color[depth == 0] = 255  # EGL ignored bg_color (came back black); paint empty pixels white
        frames.append(color)
    r.delete()
    return frames


def look_at(eye, target, up=(0, 1, 0)) -> np.ndarray:
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = s, u, -f, eye
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("object_id")
    ap.add_argument("--size_m", type=float, required=True, help="longest side in metres")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_hulls", type=int, default=16)
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--regenerate", action="store_true", help="ignore a saved raw.glb")
    ap.add_argument("--texture", action="store_true", help="paint texture with Hunyuan3D-Paint")
    ap.add_argument("--drop_shadow", type=int, default=None, metavar="MIN_BRIGHTNESS",
                    help="also cut light colourless pixels (drop shadows) at least this bright, e.g. 150")
    ap.add_argument("--mask", choices=["white", "rembg", "both"], default="white",
                    help="background removal: white-background threshold (default) or rembg/u2net")
    args = ap.parse_args()
    global MASK_METHOD, DROP_SHADOW_MIN
    MASK_METHOD = args.mask
    DROP_SHADOW_MIN = args.drop_shadow

    out = os.path.join(HERE, "assets", args.object_id)
    os.makedirs(os.path.join(out, "collision"), exist_ok=True)
    t0 = time.time()

    raw_path = os.path.join(out, "raw.glb")
    if os.path.isfile(raw_path) and not args.regenerate:  # reuse a saved generation
        raw = trimesh.load(raw_path, force="mesh")
        t_gen = 0.0
    else:
        raw, rgba = reconstruct(args.image, args.seed)
        t_gen = time.time() - t0
        raw.export(raw_path)  # saved BEFORE cleanup, so a later failure doesn't cost a regeneration
    n_raw_faces = len(raw.faces)
    cleaned = clean(raw)
    if args.texture:
        cleaned = paint_texture(cleaned, args.image)
    mesh = normalize(cleaned, args.size_m)
    mesh.export(os.path.join(out, "visual.glb"))

    hulls = collision_hulls(mesh, args.max_hulls)
    for i, h in enumerate(hulls):
        h.export(os.path.join(out, "collision", f"hull_{i:02d}.obj"))

    import imageio.v2 as imageio
    frames = render_views(mesh, args.frames)
    imageio.mimwrite(os.path.join(out, "turntable.mp4"), frames, fps=24, quality=8)
    src = Image.open(args.image).convert("RGB").resize((512, 512))
    sheet = Image.new("RGB", (512 * 5, 512), "white")
    sheet.paste(src, (0, 0))
    for k, idx in enumerate(range(0, args.frames, args.frames // 4)):
        sheet.paste(Image.fromarray(frames[idx]), (512 * (k + 1), 0))
    sheet.save(os.path.join(out, "views.png"))

    info = {
        "object_id": args.object_id, "source_image": os.path.abspath(args.image),
        "generator": "tencent/Hunyuan3D-2" + (" + Hunyuan3D-Paint turbo" if args.texture else " (shape only, untextured)"),
        "seed": args.seed, "textured": bool(args.texture),
        "size_m_longest_side": args.size_m, "extents_m": mesh.extents.round(4).tolist(),
        "faces": int(len(mesh.faces)), "raw_faces": int(n_raw_faces), "watertight": bool(mesh.is_watertight),
        "collision_hulls": len(hulls), "generation_seconds": round(t_gen, 1),
        "files": {"raw": "raw.glb", "visual": "visual.glb", "collision": "collision/", "turntable": "turntable.mp4",
                  "views": "views.png"},
    }
    with open(os.path.join(out, "asset.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

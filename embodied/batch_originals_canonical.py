"""
Textured meshes for each affordance-guided object's ORIGINAL image and its CANONICAL (vanilla) version
(2026-12-15): affordance-test/data/<id>/<id>.png -> assets/review/<id>__original__0/,
affordance-test/data/<id>/canonical/canonical.png (code/image_generation/generate_canonical.py)
-> assets/review/<id>__canonical__0/. Same steps as batch_shapes.py + batch_textures.py, with the shadow-free
combined mask (image_to_3d.cut_out "both"); the shape and paint pipelines are each loaded once.
Resumable: names whose visual_textured.glb exists are skipped (--redo <names> regenerates those).
Usage (from nvrd/, venv_3d, ONE GPU): CUDA_VISIBLE_DEVICES=<gpu> PYOPENGL_PLATFORM=egl HF_HOME=... U2NET_HOME=...
    LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib venv_3d/bin/python embodied/batch_originals_canonical.py
"""
import json
import os
import sys
import time

import trimesh
from PIL import Image

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import image_to_3d as i3d  # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), "affordance-test", "data")
OUT = os.path.join(HERE, "assets", "review")


def targets():
    for oid in sorted(d for d in os.listdir(DATA) if os.path.isfile(os.path.join(DATA, d, f"{d}.png"))):
        yield f"{oid}__original__0", os.path.join(DATA, oid, f"{oid}.png")
        c = os.path.join(DATA, oid, "canonical", "canonical.png")
        if os.path.isfile(c):
            yield f"{oid}__canonical__0", c


def main():
    import torch
    i3d.MASK_METHOD = "both"
    redo = set(sys.argv[sys.argv.index("--redo") + 1:]) if "--redo" in sys.argv else set()
    todo = [(n, f) for n, f in targets()
            if n in redo or not os.path.isfile(os.path.join(OUT, n, "visual_textured.glb"))]
    print(f"{len(todo)} meshes to make", flush=True)
    if not todo:
        return
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2")
    cleaned, cut = {}, {}
    for i, (n, path) in enumerate(todo, 1):
        out = os.path.join(OUT, n)
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        cut[n] = i3d.cut_out(Image.open(path).convert("RGB"))
        raw = pipe(image=cut[n], num_inference_steps=50, octree_resolution=380,
                   generator=torch.manual_seed(0), output_type="trimesh")[0]
        raw.export(os.path.join(out, "raw.glb"))
        mesh = i3d.clean(raw, max_faces=20000)
        i3d.normalize(mesh, 1.0).export(os.path.join(out, "visual.glb"))
        cleaned[n] = mesh
        json.dump({"name": n, "source_image": os.path.relpath(path, os.path.dirname(HERE)), "seed": 0, "mask": "both",
                   "generator": "tencent/Hunyuan3D-2 + Hunyuan3D-Paint", "faces": int(len(mesh.faces))},
                  open(os.path.join(out, "asset.json"), "w"), indent=2)
        print(f"[shape {i}/{len(todo)}] {n}: {time.time() - t0:.0f}s", flush=True)
    del pipe
    torch.cuda.empty_cache()
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    paint.enable_model_cpu_offload()
    for i, (n, _) in enumerate(todo, 1):
        t0 = time.time()
        try:
            i3d.normalize(paint(cleaned[n], image=cut[n]), 1.0).export(os.path.join(OUT, n, "visual_textured.glb"))
            print(f"[texture {i}/{len(todo)}] {n}: {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[texture {i}/{len(todo)}] {n}: FAILED {e}", flush=True)


if __name__ == "__main__":
    main()

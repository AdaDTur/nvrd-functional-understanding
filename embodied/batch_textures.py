"""
Batch texture painting (Hunyuan3D-Paint turbo, as image_to_3d.py --texture) for the review meshes made by
batch_shapes.py (2026-12-12, user: "can we get the meshes colored too"). The paint pipeline is loaded ONCE; each mesh
is the saved raw.glb, cleaned as before (<= MAX_FACES faces), painted from its source image, then normalised
(longest side 1.0) and saved as visual_textured.glb next to the untextured visual.glb.

Default targets: the selected versions (batch_shapes.selected_targets, from adjudication_results.json).
Resumable: meshes whose visual_textured.glb exists are skipped.
Usage (from nvrd/, with venv_3d, ONE GPU with ~16 GB free):
    C=/shared/nas/data/m1/adadt2/cache
    CUDA_VISIBLE_DEVICES=<gpu> PYOPENGL_PLATFORM=egl HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache \\
      LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib venv_3d/bin/python embodied/batch_textures.py
"""
import json
import os
import sys
import time
import traceback

import trimesh
from PIL import Image

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import image_to_3d as i3d  # noqa: E402
import batch_shapes as bs  # noqa: E402


def main():
    import torch
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    if "--mask_both" in sys.argv:  # paint from the same shadow-free cut-out as the shape
        i3d.MASK_METHOD = "both"
    todo = [(n, f) for n, f in dict.fromkeys(bs.selected_targets())
            if os.path.isfile(os.path.join(bs.OUT, n, "raw.glb"))
            and not os.path.isfile(os.path.join(bs.OUT, n, "visual_textured.glb"))]
    print(f"{len(todo)} meshes to texture", flush=True)
    if not todo:
        return
    t0 = time.time()
    paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    paint.enable_model_cpu_offload()
    print(f"paint pipeline loaded in {time.time() - t0:.0f}s", flush=True)
    for i, (name, path) in enumerate(todo, 1):
        out = os.path.join(bs.OUT, name)
        t1 = time.time()
        try:
            raw = trimesh.load(os.path.join(out, "raw.glb"), force="mesh")
            mesh = i3d.clean(raw, max_faces=bs.MAX_FACES)
            rgba = i3d.cut_out(Image.open(path).convert("RGB"))
            textured = paint(mesh, image=rgba)
            textured = i3d.normalize(textured, 1.0)
            textured.export(os.path.join(out, "visual_textured.glb"))
            info_p = os.path.join(out, "asset.json")
            info = json.load(open(info_p)) if os.path.isfile(info_p) else {"name": name}
            info.update(textured=True, texture_generator="Hunyuan3D-Paint (tencent/Hunyuan3D-2, CPU offload)",
                        texture_seconds=round(time.time() - t1, 1))
            json.dump(info, open(info_p, "w"), indent=2)
            print(f"[{i}/{len(todo)}] {name}: {info['texture_seconds']}s, peak GPU "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        except Exception as e:  # noqa: BLE001 -- keep going; logged
            print(f"[{i}/{len(todo)}] {name}: FAILED {e}", flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

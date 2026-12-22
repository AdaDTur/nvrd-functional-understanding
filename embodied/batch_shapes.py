"""
Batch shape-only meshes (Hunyuan3D-2, untextured) for the perturbation review page (2026-12-10): every version of
the selected sequences, i.e. each affordance-guided object's original plus levels 1-5 of its shape-deformation and
part-removal sequences (affordance-test/data/<id>/<id>.png, .../<deform|remove>/<k>.png): 11 + 22 x 5 = 121 images.

Same steps as image_to_3d.py (white-background cut-out, Hunyuan3D-2 shape at octree 380 / 50 steps, trimesh
cleanup), but the shape pipeline is loaded ONCE for all images, and the collision hulls / turntable are skipped
(the web viewer needs only the mesh). Texture painting is left for later (needs ~16 GB; the blender09 V100s have
~6.5 GB free while shared).

Outputs: embodied/assets/review/<id>__<original|deform|remove>__<k>/{raw.glb, visual.glb, asset.json}
         visual.glb = cleaned, centred, longest side 1.0 (unitless), <= MAX_FACES faces (web size)
Resumable: images whose visual.glb exists are skipped.
Usage (from nvrd/, with venv_3d, ONE GPU):
    CUDA_VISIBLE_DEVICES=<gpu> PYOPENGL_PLATFORM=egl HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache \\
      venv_3d/bin/python embodied/batch_shapes.py [ids...]
       ... --selected   only the final-level version of each selected sequence (adjudication_results.json)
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

DATA = os.path.join(os.path.dirname(HERE), "affordance-test", "data")
OUT = os.path.join(HERE, "assets", "review")
PERTS = ["deform", "remove"]
MAX_FACES = 20000
SEED = 0


def targets(ids):
    for oid in ids:
        yield f"{oid}__original__0", os.path.join(DATA, oid, f"{oid}.png")
        for p in PERTS:
            for k in range(1, 6):
                f = os.path.join(DATA, oid, p, f"{k}.png")
                if os.path.isfile(f):
                    yield f"{oid}__{p}__{k}", f


SELECTED = os.path.join(os.path.dirname(os.path.dirname(HERE)), "prolific-novel-concepts", "perturbation-study",
                        "adjudication_results.json")


def selected_targets():
    """--selected (2026-12-10, user: "only do the selected one"): the final-level version of each selected sequence
    (majority vote of the adjudicators, median where there is no majority)."""
    seqs = json.load(open(SELECTED))["sequences"]
    for key, v in sorted(seqs.items()):
        oid, p = key.split("/")
        k = v["final"]
        if k > 0:
            yield f"{oid}__{p}__{k}", os.path.join(DATA, oid, p, f"{k}.png")
        else:
            yield f"{oid}__original__0", os.path.join(DATA, oid, f"{oid}.png")


def main():
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    if "--mask_both" in sys.argv:  # 2026-12-12: drop shadows became floating slabs (mesh_qa.py); see cut_out "both"
        i3d.MASK_METHOD = "both"
    if "--selected" in sys.argv:
        all_targets = list(dict.fromkeys(selected_targets()))
        ids = sorted({n.split("__")[0] for n, _ in all_targets})
    else:
        ids = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(
            d for d in os.listdir(DATA) if os.path.isfile(os.path.join(DATA, d, f"{d}.png")))
        all_targets = list(targets(ids))
    todo = [(n, f) for n, f in all_targets if not os.path.isfile(os.path.join(OUT, n, "visual.glb"))]
    print(f"{len(todo)} meshes to make ({len(ids)} objects)", flush=True)
    if not todo:
        return
    t_load = time.time()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2")
    print(f"pipeline loaded in {time.time() - t_load:.0f}s; GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    for i, (name, path) in enumerate(todo, 1):
        out = os.path.join(OUT, name)
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        try:
            raw_path = os.path.join(out, "raw.glb")
            if os.path.isfile(raw_path):
                raw = trimesh.load(raw_path, force="mesh")
            else:
                rgba = i3d.cut_out(Image.open(path).convert("RGB"))
                raw = pipe(image=rgba, num_inference_steps=50, octree_resolution=380,
                           generator=torch.manual_seed(SEED), output_type="trimesh")[0]
                raw.export(raw_path)  # before cleanup, so a later failure doesn't cost a regeneration
            mesh = i3d.normalize(i3d.clean(raw, max_faces=MAX_FACES), 1.0)
            mesh.export(os.path.join(out, "visual.glb"))
            info = {"name": name, "source_image": os.path.relpath(path, os.path.dirname(HERE)),
                    "generator": "tencent/Hunyuan3D-2 (shape only, untextured)", "seed": SEED, "mask": i3d.MASK_METHOD,
                    "faces": int(len(mesh.faces)), "raw_faces": int(len(raw.faces)),
                    "seconds": round(time.time() - t0, 1)}
            json.dump(info, open(os.path.join(out, "asset.json"), "w"), indent=2)
            print(f"[{i}/{len(todo)}] {name}: {info['faces']} faces, {info['seconds']}s, "
                  f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        except Exception as e:  # noqa: BLE001 -- keep going; the failure is logged
            print(f"[{i}/{len(todo)}] {name}: FAILED {e}", flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

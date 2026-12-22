"""
Retry review meshes that mesh_qa.py still judges "bad" with other Hunyuan3D-2 seeds (2026-12-15), and keep the best.

  python embodied/retry_seeds.py generate <names...>   (venv_3d, ONE GPU): for each name and SEEDS, shape (combined
         white + learned mask, cut_out "both") -> clean -> texture (Hunyuan3D-Paint) -> normalise; saved to
         embodied/assets/review_seeds/<name>/seed<k>/{raw.glb, visual.glb, visual_textured.glb}
  python embodied/retry_seeds.py judge <names...>      (venv; OPENROUTER_API_KEY, PLAYWRIGHT_PY): mesh_qa.py's renders
         + judge on every candidate -> review_seeds/<name>/qa.json
  python embodied/retry_seeds.py pick <names...>       : if a candidate beats the current mesh (ok > minor > bad), back up
         the current files to review_seeds/<name>/seed0_previous/ and copy the candidate into assets/review/<name>/
"""
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
REVIEW = os.path.join(HERE, "assets", "review")
SEEDS_DIR = os.path.join(HERE, "assets", "review_seeds")
SEEDS = [1, 2, 3]
RANK = {"ok": 0, "minor": 1, "bad": 2}


def generate(names):
    import torch
    import trimesh
    from PIL import Image
    import image_to_3d as i3d
    import mesh_qa as mq
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    # combined shadow-free mask by default; RETRY_MASK=white for thin parts the learned remover drops (the canonical
    # screwdriver's shaft disappeared under "both", 2026-12-15)
    i3d.MASK_METHOD = os.environ.get("RETRY_MASK", "both")
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2")
    cleaned = {}
    for n in names:
        rgba = i3d.cut_out(Image.open(mq.source_image(n)).convert("RGB"))
        for s in SEEDS:
            out = os.path.join(SEEDS_DIR, n, f"seed{s}")
            os.makedirs(out, exist_ok=True)
            t0 = time.time()
            raw = pipe(image=rgba, num_inference_steps=50, octree_resolution=380,
                       generator=torch.manual_seed(s), output_type="trimesh")[0]
            raw.export(os.path.join(out, "raw.glb"))
            mesh = i3d.clean(raw, max_faces=20000)
            i3d.normalize(mesh, 1.0).export(os.path.join(out, "visual.glb"))
            cleaned[(n, s)] = mesh
            print(f"shape {n} seed {s}: {time.time() - t0:.0f}s", flush=True)
    del pipe
    torch.cuda.empty_cache()
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    paint.enable_model_cpu_offload()
    for (n, s), mesh in cleaned.items():
        t0 = time.time()
        rgba = i3d.cut_out(Image.open(mq.source_image(n)).convert("RGB"))
        i3d.normalize(paint(mesh, image=rgba), 1.0).export(os.path.join(SEEDS_DIR, n, f"seed{s}", "visual_textured.glb"))
        print(f"texture {n} seed {s}: {time.time() - t0:.0f}s", flush=True)


def texture(names):
    """paint seed meshes that already have a shape (seed<k>/visual.glb) but no texture yet (2026-12-22: the texturing
    step failed on blender14's H100s until custom_rasterizer was rebuilt for sm_90)"""
    import torch
    import trimesh
    from PIL import Image
    import image_to_3d as i3d
    import mesh_qa as mq
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    i3d.MASK_METHOD = os.environ.get("RETRY_MASK", "both")
    paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    paint.enable_model_cpu_offload()
    for n in names:
        rgba = i3d.cut_out(Image.open(mq.source_image(n)).convert("RGB"))
        for s in SEEDS:
            d = os.path.join(SEEDS_DIR, n, f"seed{s}")
            if not os.path.isfile(os.path.join(d, "visual.glb")) or os.path.isfile(os.path.join(d, "visual_textured.glb")):
                continue
            t0 = time.time()
            raw = trimesh.load(os.path.join(d, "raw.glb"), force="mesh")
            mesh = i3d.clean(raw, max_faces=20000)
            i3d.normalize(paint(mesh, image=rgba), 1.0).export(os.path.join(d, "visual_textured.glb"))
            print(f"texture {n} seed {s}: {time.time() - t0:.0f}s", flush=True)
            torch.cuda.empty_cache()


def judge(names):
    import io
    from PIL import Image
    import mesh_qa as mq
    keys = [f"{n}@{s}" for n in names for s in SEEDS]
    paths = {f"{n}@{s}": os.path.join(SEEDS_DIR, n, f"seed{s}", "visual_textured.glb") for n in names for s in SEEDS}
    views = mq.render_all(keys, paths)
    for n in names:
        res = {}
        for s in SEEDS:
            src = Image.open(mq.source_image(n)).convert("RGB").resize((512, 512))
            imgs = [mq.png(src)] + views[f"{n}@{s}"]
            sheet = Image.new("RGB", (512 * 5, 512), "white")
            for i, b in enumerate(imgs):
                sheet.paste(Image.open(io.BytesIO(b)).convert("RGB"), (512 * i, 0))
            sheet.save(os.path.join(SEEDS_DIR, n, f"seed{s}", "qa_views.png"))
            res[f"seed{s}"] = mq.ask(imgs)
            print(f"{n} seed {s}: {res[f'seed{s}'].get('verdict')} -- {res[f'seed{s}'].get('summary')}", flush=True)
        json.dump(res, open(os.path.join(SEEDS_DIR, n, "qa.json"), "w"), indent=2)


def pick(names):
    qa_all = json.load(open(os.path.join(REVIEW, "mesh_qa.json")))
    for n in names:
        cur = qa_all.get(n, {}).get("verdict", "bad")
        cand = json.load(open(os.path.join(SEEDS_DIR, n, "qa.json")))
        best = min(cand.items(), key=lambda kv: RANK.get(kv[1].get("verdict"), 3))
        if RANK.get(best[1].get("verdict"), 3) >= RANK.get(cur, 2):
            print(f"{n}: kept the current mesh ({cur}); best candidate {best[0]} was {best[1].get('verdict')}")
            continue
        prev = os.path.join(SEEDS_DIR, n, "seed0_previous")
        os.makedirs(prev, exist_ok=True)
        for f in ("raw.glb", "visual.glb", "visual_textured.glb", "asset.json", "qa_views.png"):
            if os.path.isfile(os.path.join(REVIEW, n, f)):
                shutil.copy2(os.path.join(REVIEW, n, f), prev)
        src = os.path.join(SEEDS_DIR, n, best[0])
        for f in ("raw.glb", "visual.glb", "visual_textured.glb", "qa_views.png"):
            shutil.copy2(os.path.join(src, f), os.path.join(REVIEW, n, f))
        info = json.load(open(os.path.join(REVIEW, n, "asset.json")))
        info.update(seed=int(best[0][4:]), mask=os.environ.get("RETRY_MASK", "both"), textured=True, note="picked from seed retries (retry_seeds.py)")
        json.dump(info, open(os.path.join(REVIEW, n, "asset.json"), "w"), indent=2)
        qa_all[n] = {**best[1], "textured": True, "seed": int(best[0][4:])}
        print(f"{n}: replaced ({cur} -> {best[1].get('verdict')}, {best[0]})")
    json.dump(qa_all, open(os.path.join(REVIEW, "mesh_qa.json"), "w"), indent=2)


if __name__ == "__main__":
    {"generate": generate, "texture": texture, "judge": judge, "pick": pick}[sys.argv[1]](sys.argv[2:])

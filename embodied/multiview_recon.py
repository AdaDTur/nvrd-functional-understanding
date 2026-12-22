"""
Multi-view reconstruction (Hunyuan3D-2mv) for a review mesh single-view Hunyuan3D-2 keeps getting wrong (2026-12-15:
peel_vegetable__deform__5). Views come from multiview_views.py (embodied/assets/review_seeds/<name>/mv/<view>.png).

  generate <name> <views...>  (venv_3d, one GPU): cut out each view (combined mask), Hunyuan3D-2mv shape
         (tencent/Hunyuan3D-2mv, hunyuan3d-dit-v2-mv), clean, texture with Hunyuan3D-Paint from the front view,
         normalise -> review_seeds/<name>/mv/{raw.glb, visual.glb, visual_textured.glb}
  judge <name>                (venv): mesh_qa renders + external judge -> review_seeds/<name>/mv/qa.json
  pick <name>                 : if better than the current mesh (ok > minor > bad), back up the current files to
         review_seeds/<name>/before_mv/ and copy the multi-view mesh into assets/review/<name>/
"""
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
REVIEW = os.path.join(HERE, "assets", "review")
RANK = {"ok": 0, "minor": 1, "bad": 2}


def mv_dir(name):
    return os.path.join(HERE, "assets", "review_seeds", name, "mv")


def generate(name, views):
    import torch
    from PIL import Image
    import image_to_3d as i3d
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    i3d.MASK_METHOD = os.environ.get("MV_MASK", "both")
    d = mv_dir(name)
    images = {v: i3d.cut_out(Image.open(os.path.join(d, f"{v}.png")).convert("RGB")) for v in views}
    t0 = time.time()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2mv", subfolder="hunyuan3d-dit-v2-mv",
                                                            variant="fp16")
    print(f"multi-view pipeline loaded in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    raw = pipe(image=images, num_inference_steps=50, octree_resolution=380, num_chunks=20000,
               generator=torch.manual_seed(0), output_type="trimesh")[0]
    raw.export(os.path.join(d, "raw.glb"))
    mesh = i3d.clean(raw, max_faces=20000)
    i3d.normalize(mesh, 1.0).export(os.path.join(d, "visual.glb"))
    print(f"shape ({'+'.join(views)}): {time.time() - t0:.0f}s, {len(mesh.faces)} faces", flush=True)
    del pipe
    torch.cuda.empty_cache()
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    paint.enable_model_cpu_offload()
    i3d.normalize(paint(mesh, image=images["front"]), 1.0).export(os.path.join(d, "visual_textured.glb"))
    json.dump({"views": views, "mask": i3d.MASK_METHOD, "generator": "tencent/Hunyuan3D-2mv + Hunyuan3D-Paint"},
              open(os.path.join(d, "mv.json"), "w"), indent=2)
    print("texture done", flush=True)


def judge(name):
    import io
    from PIL import Image
    import mesh_qa as mq
    d = mv_dir(name)
    views = mq.render_all([f"{name}@mv"], {f"{name}@mv": os.path.join(d, "visual_textured.glb")})[f"{name}@mv"]
    imgs = [mq.png(Image.open(mq.source_image(name)).convert("RGB").resize((512, 512)))] + views
    sheet = Image.new("RGB", (512 * 5, 512), "white")
    for i, b in enumerate(imgs):
        sheet.paste(Image.open(io.BytesIO(b)).convert("RGB"), (512 * i, 0))
    sheet.save(os.path.join(d, "qa_views.png"))
    v = mq.ask(imgs)
    json.dump(v, open(os.path.join(d, "qa.json"), "w"), indent=2)
    print(f"{name} multi-view: {v.get('verdict')} -- {v.get('summary')}", flush=True)


def pick(name):
    d = mv_dir(name)
    qa_all = json.load(open(os.path.join(REVIEW, "mesh_qa.json")))
    cur, new = qa_all.get(name, {}).get("verdict", "bad"), json.load(open(os.path.join(d, "qa.json")))
    if RANK.get(new.get("verdict"), 3) >= RANK.get(cur, 2):
        print(f"{name}: kept the current mesh ({cur}); multi-view was {new.get('verdict')}")
        return
    prev = os.path.join(os.path.dirname(d), "before_mv")
    os.makedirs(prev, exist_ok=True)
    for f in ("raw.glb", "visual.glb", "visual_textured.glb", "asset.json", "qa_views.png"):
        if os.path.isfile(os.path.join(REVIEW, name, f)):
            shutil.copy2(os.path.join(REVIEW, name, f), prev)
    for f in ("raw.glb", "visual.glb", "visual_textured.glb", "qa_views.png"):
        shutil.copy2(os.path.join(d, f), os.path.join(REVIEW, name, f))
    info_p = os.path.join(REVIEW, name, "asset.json")
    info = json.load(open(info_p))
    info.update(json.load(open(os.path.join(d, "mv.json"))), note="multi-view reconstruction (multiview_recon.py)")
    json.dump(info, open(info_p, "w"), indent=2)
    qa_all[name] = {**new, "textured": True, "multiview": True}
    json.dump(qa_all, open(os.path.join(REVIEW, "mesh_qa.json"), "w"), indent=2)
    print(f"{name}: replaced ({cur} -> {new.get('verdict')}, multi-view)")


if __name__ == "__main__":
    mode, name = sys.argv[1], sys.argv[2]
    {"generate": lambda: generate(name, sys.argv[3:] or ["front", "back", "right"]),
     "judge": lambda: judge(name), "pick": lambda: pick(name)}[mode]()

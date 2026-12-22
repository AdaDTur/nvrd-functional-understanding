"""
Part-level decomposition of a generated mesh with Hunyuan3D-Part (2026-12-16, user: "generate these 3D meshes at a
part level, such that when the agent is inspecting the object, it can zoom in on, remove, and inspect single parts").

Pipeline (third_party/Hunyuan3D-Part, weights tencent/Hunyuan3D-Part):
  P3-SAM   native 3D part segmentation of the whole mesh -> part masks and part bounding boxes
  X-Part   generates each part as its own closed mesh inside its box, conditioned on the whole object
Then, here:
  colour   X-Part outputs geometry only, so each part's vertices take the colour of the nearest point on the textured
           whole-object mesh (visual.glb)
  split    the textured whole-object mesh itself, cut into parts by assigning every face to the nearest generated part
           (open shells, but with the exact original texture), for comparison with the completed parts

Outputs: embodied/assets/<name>/parts/
  parts_completed.glb   one node per X-Part part (vertex colours), names part_00, part_01, ...
  parts_split.glb       the original textured mesh, one node per part (same indices)
  xpart_raw.glb, xpart_bbox.glb, xpart_input_bbox.glb, xpart_explode.glb   the pipeline's own outputs
  parts.json            per part: faces, bbox, centre, share of the object's surface
Usage (from nvrd/, venv_part, ONE GPU):
  CUDA_VISIBLE_DEVICES=0 HF_HOME=... venv_part/bin/python embodied/part_decompose.py <name> [--fp16] [--merge_repeats]
  <name>: a folder under embodied/assets/, e.g. pump_air or review/comb_hair__original__0 (a study mesh)
  --post: redo only the CPU post-processing from the saved parts/xpart_raw.glb
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
HP = os.path.join(HERE, "third_party", "Hunyuan3D-Part")
SONATA_DIR = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache")), "sonata")


def patch_sonata():
    """V100s have no flash attention; P3-SAM also wants to download Sonata to /root/sonata."""
    import importlib
    for modname in ("models.sonata.model", "partgen.models.sonata.model"):
        m = importlib.import_module(modname)
        if getattr(m, "_patched", False):
            continue
        cls, load = m.PointTransformerV3, m.load
        orig_init = cls.__init__

        def init(self, *a, _o=orig_init, **k):
            k["enable_flash"] = False
            _o(self, *a, **k)
        cls.__init__ = init

        def load_(name="sonata", repo_id="facebook/sonata", download_root=None, custom_config=None, ckpt_only=False,
                  _l=load):
            return _l(name, repo_id, SONATA_DIR, custom_config, ckpt_only)
        m.load = load_
        pkg = importlib.import_module(modname.rsplit(".", 1)[0])
        pkg.load = load_
        m._patched = True


def patch_attention(max_bytes=128 * 2**20):
    """V100s have no flash attention, so PyTorch materialises the full score table (20 GB for one part's 81920 points x
    4096 latents). Compute attention in slices of queries instead: same result, memory bounded by max_bytes. Must run
    before partgen is imported (two of its modules keep their own reference to the function)."""
    import torch
    import torch.nn.functional as F
    full = F.scaled_dot_product_attention
    seen = set()
    if getattr(full, "_sliced", False):
        return

    def sliced(q, k, v, *a, **kw):
        lq, lk = q.shape[-2], k.shape[-2]
        rows = q.numel() // (lq * q.shape[-1])  # batch x heads
        per_q = rows * lk * 4
        if a or kw.get("attn_mask") is not None or per_q * lq <= max_bytes:
            return full(q, k, v, *a, **kw)
        step = max(1, max_bytes // per_q)
        key = (tuple(q.shape), tuple(k.shape), q.dtype)
        if key not in seen:
            seen.add(key)
            print(f"  sliced attention: q {tuple(q.shape)} k {tuple(k.shape)} {q.dtype}, {step} queries per slice", flush=True)
        # explicit matmul / softmax / matmul per slice: the built-in kernel on V100s allocated ~2.5 GB per slice
        scale = kw.get("scale") or q.shape[-1] ** -0.5
        kt = k.transpose(-2, -1)
        out = torch.empty(q.shape[:-1] + (v.shape[-1],), dtype=q.dtype, device=q.device)
        for i in range(0, lq, step):
            w = torch.matmul(q[..., i:i + step, :], kt).float().mul_(scale).softmax(-1).to(v.dtype)
            out[..., i:i + step, :] = torch.matmul(w, v)
            del w
        return out
    sliced._sliced = True
    F.scaled_dot_product_attention = sliced
    torch.nn.functional.scaled_dot_product_attention = sliced


def colour_parts(parts, textured, n_samples=400000):
    """vertex colours for each part from the nearest point on the textured mesh (k-d tree over dense surface samples;
    trimesh's exact closest-point query was far too slow at this size)"""
    import trimesh
    from scipy.spatial import cKDTree
    tex = textured
    mat = tex.visual.material
    img = np.asarray((getattr(mat, "baseColorTexture", None) or mat.image).convert("RGB"))
    H, W = img.shape[:2]
    pts, fid = trimesh.sample.sample_surface(tex, n_samples, seed=0)
    bary = trimesh.triangles.points_to_barycentric(tex.triangles[fid], pts)
    fuv = (tex.visual.uv[tex.faces[fid]] * bary[:, :, None]).sum(1)
    x = np.clip((fuv[:, 0] % 1) * (W - 1), 0, W - 1).astype(int)
    y = np.clip((1 - fuv[:, 1] % 1) * (H - 1), 0, H - 1).astype(int)
    cols = img[y, x]
    tree = cKDTree(pts)
    out = []
    for p in parts:
        _, idx = tree.query(p.vertices)
        q = p.copy()
        q.visual = trimesh.visual.ColorVisuals(q, vertex_colors=np.concatenate(
            [cols[idx], np.full((len(idx), 1), 255)], 1).astype(np.uint8))
        out.append(q)
    return out


def main():
    name = sys.argv[1]
    fp16 = "--fp16" in sys.argv
    import torch
    import trimesh
    os.chdir(os.path.join(HP, "XPart"))  # the code appends "../P3-SAM" relative to the working directory
    sys.path[:0] = [os.path.join(HP, "XPart"), os.path.join(HP, "XPart", "partgen"), os.path.join(HP, "P3-SAM"),
                    os.path.join(HERE, "third_party", "shims")]  # torch_scatter / torch_cluster stand-ins
    patch_attention()
    patch_sonata()
    from partgen.partformer_pipeline import PartFormerPipeline
    import pytorch_lightning as pl
    pl.seed_everything(2026, workers=True)
    src, out = mesh_paths(name)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    dtype = torch.float16 if fp16 else torch.float32
    pipe = PartFormerPipeline.from_pretrained(model_path="tencent/Hunyuan3D-Part", verbose=True)
    print(f"loaded in {time.time() - t0:.0f}s, GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    # 16 GB V100: P3-SAM (part boxes) and X-Part do not fit on the GPU together. Stage 1 runs the pipeline with X-Part
    # still on the CPU only until the boxes are predicted; stage 2 moves P3-SAM off and X-Part on, and reuses the boxes
    # (same seed, so the same preprocessed mesh).
    t0 = time.time()
    given = None
    if "--boxes" in sys.argv:  # one box per NAMED part (parts_from_images.py boxes.npy, mesh coordinates): no P3-SAM
        bp = sys.argv[sys.argv.index("--boxes") + 1]
        given = torch.from_numpy(np.load(bp)).float()
        names = json.load(open(os.path.join(os.path.dirname(bp), "parts.json")))
        json.dump({"names": [n["name"] for n in names], "boxes": given.tolist()},
                  open(os.path.join(out, "named_boxes.json"), "w"), indent=1)
        print(f"boxes from {bp}: {[n['name'] for n in names]}", flush=True)
    cache = {}
    if given is None:
        predict, cache = pipe.predict_bbox, {}

        class _Boxes(Exception):
            pass

        def stage1(mesh, seed=42):
            cache["aabb"] = predict(mesh, seed=seed)
            raise _Boxes()
        pipe.predict_bbox = stage1
        pipe.device, pipe.dtype = torch.device("cuda"), dtype  # normally set by pipe.to(); the models stay on the CPU here
        try:
            pipe(mesh_path=src, octree_resolution=512, output_type="trimesh")
        except _Boxes:
            pass
        print(f"P3-SAM: {cache['aabb'].shape[0]} part boxes in {time.time() - t0:.0f}s, peak GPU "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        raw = cache["aabb"]
        np.save(os.path.join(out, "p3sam_boxes.npy"), raw.cpu().numpy())
        for i, b in enumerate(raw.reshape(-1, 2, 3)):
            e = (b[1] - b[0]).tolist()
            print(f"  box {i:02d}: extents {[round(x, 3) for x in e]}", flush=True)
        if "--merge_repeats" in sys.argv:
            flat = raw.reshape(-1, 2, 3)
            merged, groups = merge_repeats(flat)
            cache["aabb"] = merged.reshape((1,) * (raw.dim() - 3) + tuple(merged.shape)) if raw.dim() > 3 else merged
            print(f"merge_repeats: {len(groups)} group(s) {groups} -> {merged.shape[0]} boxes", flush=True)
    import gc
    pipe.bbox_predictor.model.cpu()
    pipe.bbox_predictor = None  # stage 2 never predicts boxes; drop P3-SAM and anything it cached on the GPU
    gc.collect()
    torch.cuda.empty_cache()
    print(f"after stage 1 cleanup: GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated", flush=True)
    torch.cuda.reset_peak_memory_stats()
    pipe.predict_bbox = lambda mesh, seed=42: cache["aabb"]  # unused with --boxes (aabb passed directly)
    # X-Part's conditioner (3 encoders), DiT and VAE together do not fit either: keep only the module that is about to
    # run on the GPU (forward pre-hooks swap the others to the CPU)
    pipe.to(dtype=dtype)
    pipe.conditioner.seg_feat_encoder.float()  # Sonata (sparse convolutions) runs in float32 in X-Part's own code
    pipe.device = torch.device("cuda")
    mods = [pipe.conditioner, pipe.model, pipe.vae]

    def only_on_gpu(active):
        def hook(*_):
            if next(active.parameters()).is_cuda:
                return
            for m in mods:
                if m is not active:
                    m.cpu()
            gc.collect()
            torch.cuda.empty_cache()
            active.cuda()
            print(f"  on GPU: {type(active).__name__}, {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated",
                  flush=True)
        return hook
    for m in mods:
        m.register_forward_pre_hook(only_on_gpu(m))
    # the part encoder encodes all parts (81920 points each) in one batch; one part at a time fits
    enc = pipe.conditioner.geo_encoder.local_encoder
    whole_batch = enc.encode_shape

    def encode_shape_chunked(surface, return_pc_info=False):
        outs = [whole_batch(surface[i:i + 1], return_pc_info=True) for i in range(surface.shape[0])]
        lat = torch.cat([o[0] for o in outs], 0)
        infos = tuple(torch.cat([o[1][j] for o in outs], 0) if torch.is_tensor(outs[0][1][j]) else outs[0][1][j]
                      for j in range(len(outs[0][1])))
        return (lat, infos) if return_pc_info else lat
    enc.encode_shape = encode_shape_chunked
    t0 = time.time()
    obj_mesh, (out_bbox, mesh_gt_bbox, explode) = pipe(mesh_path=src, aabb=given, octree_resolution=512,
                                                       output_type="trimesh")
    print(f"X-Part ({dtype}): parts generated in {time.time() - t0:.0f}s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    for f, g in (("xpart_raw.glb", obj_mesh), ("xpart_bbox.glb", out_bbox), ("xpart_input_bbox.glb", mesh_gt_bbox),
                 ("xpart_explode.glb", explode)):
        g.export(os.path.join(out, f))

    postprocess(name, obj_mesh, str(dtype))


def mesh_paths(name):
    """(textured source mesh, output dir) for embodied/assets/<name>; study meshes (name "review/<id>__<pert>__<k>",
    from batch_shapes.py) keep their texture in visual_textured.glb"""
    d = os.path.join(HERE, "assets", name)
    tex = os.path.join(d, "visual_textured.glb")
    return (tex if os.path.isfile(tex) else os.path.join(d, "visual.glb")), os.path.join(d, "parts")


def merge_repeats(aabb, max_share=0.05, size_ratio=1.6, min_group=3):
    """Merge repeated small parts (comb teeth, tines, bristles) into ONE box, so X-Part generates them as one part
    (2026-12-16, user: "treat things like the teeth/tines as one cohesive part, even if technically disconnected").
    aabb: [K, 2, 3] (min, max). A box is a candidate if its volume is under max_share of the union box; candidates whose
    sorted extents agree within size_ratio are grouped; groups of >= min_group become their union box."""
    import torch
    a = aabb.clone().float()
    ext = (a[:, 1] - a[:, 0]).clamp(min=1e-6)
    vol = ext.prod(-1)
    total = (a[:, 1].max(0).values - a[:, 0].min(0).values).clamp(min=1e-6).prod()
    shape = ext.sort(-1).values
    cand = [i for i in range(len(a)) if vol[i] < max_share * total]
    groups, used = [], set()
    for i in cand:
        if i in used:
            continue
        g = [j for j in cand if j not in used and bool(((shape[i] / shape[j]).clamp(min=1e-6).log().abs()
                                                         <= np.log(size_ratio)).all())]
        if len(g) >= min_group:
            groups.append(g)
            used.update(g)
    keep = [a[i] for i in range(len(a)) if i not in used]
    merged = [torch.stack([a[g, 0].min(0).values, a[g, 1].max(0).values]) for g in groups]
    out = torch.stack(keep + merged).to(aabb.dtype)
    return out, groups


def decimate(m, max_faces=15000):
    """quadric decimation with pymeshlab (the raw parts are ~27 MB together, too heavy for the web page)"""
    import pymeshlab
    import trimesh
    if len(m.faces) <= max_faces:
        return m
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(m.vertices, m.faces))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=max_faces, preservenormal=True, planarquadric=True)
    c = ms.current_mesh()
    return trimesh.Trimesh(c.vertex_matrix(), c.face_matrix(), process=True)


def postprocess(name, obj_mesh=None, dtype=""):
    """CPU only: align X-Part's parts to visual.glb, colour them, cut the textured mesh along them, write parts.json.
    With obj_mesh=None, reads the saved parts/xpart_raw.glb (python embodied/part_decompose.py <name> --post)."""
    import trimesh
    src, out = mesh_paths(name)
    if obj_mesh is None:
        obj_mesh = trimesh.load(os.path.join(out, "xpart_raw.glb"))
    # parts in the frame of visual.glb (X-Part normalises its input; align by bounding boxes)
    parts = [decimate(g) for g in (obj_mesh.dump() if isinstance(obj_mesh, trimesh.Scene) else [obj_mesh]) if len(g.faces)]
    textured = trimesh.load(src, force="mesh")
    whole = trimesh.util.concatenate(parts)
    s = textured.extents.max() / whole.extents.max()
    shift = textured.bounds.mean(0) - whole.bounds.mean(0) * s
    for p in parts:
        p.apply_scale(s)
        p.apply_translation(shift)
    print(f"post: {len(parts)} parts, {sum(len(p.faces) for p in parts)} faces after decimation", flush=True)
    coloured = colour_parts(parts, textured)
    print("post: coloured", flush=True)
    sc = trimesh.Scene()
    for i, p in enumerate(coloured):
        sc.add_geometry(p, node_name=f"part_{i:02d}", geom_name=f"part_{i:02d}")
    sc.export(os.path.join(out, "parts_completed.glb"))

    # split the original textured surface by nearest generated part
    cen = textured.triangles_center
    from scipy.spatial import cKDTree
    samp = [trimesh.sample.sample_surface(p, 60000, seed=0)[0] for p in parts]
    owner = np.concatenate([np.full(len(x), i) for i, x in enumerate(samp)])
    _, idx = cKDTree(np.concatenate(samp)).query(cen)
    label = owner[idx]
    sp = trimesh.Scene()
    info = []
    for i, p in enumerate(parts):
        fi = np.where(label == i)[0]
        if len(fi):
            sub = textured.submesh([fi], append=True)
            sp.add_geometry(sub, node_name=f"part_{i:02d}", geom_name=f"part_{i:02d}")
        info.append({"part": f"part_{i:02d}", "faces_completed": int(len(p.faces)), "faces_split": int(len(fi)),
                     "surface_share": round(float(textured.area_faces[fi].sum() / textured.area), 3),
                     "centre": [round(float(x), 4) for x in p.bounds.mean(0)],
                     "bbox": [[round(float(x), 4) for x in b] for b in p.bounds]})
    sp.export(os.path.join(out, "parts_split.glb"))
    nb = os.path.join(out, "named_boxes.json")
    if os.path.isfile(nb):  # --boxes run: each part takes the name of the box it overlaps most
        nbj = json.load(open(nb))
        bx = np.array(nbj["boxes"])
        for rec, p in zip(info, parts):
            lo, hi = p.bounds
            inter = np.clip(np.minimum(hi, bx[:, 1]) - np.maximum(lo, bx[:, 0]), 0, None).prod(-1)
            rec["name"] = nbj["names"][int(inter.argmax())]
    json.dump({"object": name, "source_mesh": src, "n_parts": len(parts), "dtype": dtype,
               "generator": "tencent/Hunyuan3D-Part (P3-SAM + X-Part light)", "parts": info},
              open(os.path.join(out, "parts.json"), "w"), indent=2)
    print(f"{len(parts)} parts -> {out}", flush=True)
    for r in info:
        print(f"  {r['part']}: {r['faces_completed']} faces, {r['surface_share']:.0%} of the surface", flush=True)


if __name__ == "__main__":
    if "--post" in sys.argv:
        postprocess(sys.argv[1])
    else:
        main()

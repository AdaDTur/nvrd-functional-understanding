"""
Part split from hand-drawn regions (2026-12-19; regions from prolific-novel-concepts/perturbation-study/regions.html,
saved to the study sheet as group "part-regions" or downloaded as part_regions_<object>.json).

  python embodied/regions_to_parts.py <regions.json> [asset]     (venv_part, CPU)
     asset defaults to review/<item> (e.g. review/comb_hair__canonical__0), or review/<object>__original__0 for saves
     made before items existed; to process the newest saves from the sheet use pull_regions.py
1. rough polygons -> label image, with EXACTLY the page's rule (regions.js interpret(), 256 x 256 grid):
     the object = the photo's non-white pixels; a pixel covered by several regions goes to the smallest region;
     object pixels no region covers take the nearest labelled pixel (4-neighbour search through the object first,
     then across the background for object pieces no region reaches)
2. labels -> mesh faces: the whole mesh is fitted to the photo outline (parts_from_images.fit_view), each VISIBLE face
   takes the label under its centre, hidden faces the nearest visible face's label
3. part per face in one solve (part_cut.solve, 2026-12-29): the outline decides away from the drawn line; near it, and on
   the side the photo does not show, colours and concave creases do; small stray pieces join the part around them
   (before 2026-12-29: majority smoothing, a crease / colour minimum cut and a thin-piece rule; see git history)
4. optional overrides: front.json (regions drawn in front), paint.json (3D paint)
5. smooth cut curves: triangles near the cuts are split finer, the parts' weights diffused with each part's area kept, and
   the triangles clipped exactly where two parts' weights are equal (positions and texture coordinates interpolated)
6. caps: the holes the cutting left are closed; openings the source mesh already had stay open
Outputs in <asset>/user_parts/: split.glb (one node per part, named part_00...), boxes.npy (one 3D box per part, for
part_decompose.py --boxes), parts.json [{part, name, surface_share}], labels_2d.png (the interpreted label image)
"""
import json
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import parts_from_images as pf  # noqa: E402
import part_cut as cut  # noqa: E402

N = 256
FRONT_OPEN_PX = 4  # 2026-12-29: front.json regions lock their stretches narrower than ~2x this (256-grid pixels)
CAP_MAX_SHARE = None  # 2026-12-22 (user: hammer parts still hollow; cut openings were 40-67% of the part): every opening
                      # the CUT made is capped; openings already in the source mesh are left (was: cap only < 0.35)


def topology(mesh):
    """faces on vertices merged by position (texture seams duplicate vertices and would cut the connectivity), the
    position-merged mesh, and the original-vertex -> merged-vertex map"""
    import trimesh
    uniq, inv = np.unique(np.round(mesh.vertices, 6), axis=0, return_inverse=True)
    topo = trimesh.Trimesh(vertices=uniq, faces=inv[mesh.faces], process=False)
    return topo, inv.reshape(-1)


def apply_paint(topo, labels, paint, names):
    """2026-12-22 (user: 3D paint brush): strokes painted on the review page's part viewer (paint.json:
    {"strokes": [{"part": "part_01", "name", "radius", "points": [[x, y, z], ...]}]}, in the mesh's own coordinates)
    give every face whose centre is within a stroke's radius of one of its points that part, later strokes over
    earlier ones. Returns the new labels and the painted vertices' parts (vertex -> part, -1 = not painted), which the
    smoothing then keeps fixed."""
    from scipy.spatial import cKDTree
    lab = labels.copy()
    tree = cKDTree(topo.triangles_center)
    painted = np.full(len(lab), -1)
    for st in paint.get("strokes", []):
        k = names.index(st["name"]) if st.get("name") in names else int(st["part"].split("_")[-1])
        for f in tree.query_ball_point(np.array(st["points"], float), float(st["radius"])):
            painted[f] = k
    lab[painted >= 0] = painted[painted >= 0]
    print(f"  paint: {(painted >= 0).mean():.1%} of the faces painted ({len(paint.get('strokes', []))} strokes)", flush=True)
    return lab, painted


def smooth_split(mesh, topo, inv, W, n_parts):
    """W: per-vertex part weights (part_cut.smooth). Per part: whole faces where the part clearly wins, boundary faces
    clipped at equal weight (smooth curves); returns [trimesh] (textured like the source mesh)"""
    import trimesh
    nv = len(topo.vertices)
    uv = getattr(mesh.visual, "uv", None)
    out = []
    for k in range(n_parts):
        others = np.delete(W, k, axis=1).max(1) if n_parts > 1 else np.zeros(nv)
        fv = (W[:, k] - others)[inv]  # per ORIGINAL vertex
        sv = fv[mesh.faces]
        keep = (sv > 0).all(1)
        mixed = (sv > 0).any(1) & ~keep
        P, U, F = [mesh.vertices[mesh.faces[keep]].reshape(-1, 3)], [], []
        if uv is not None:
            U.append(uv[mesh.faces[keep]].reshape(-1, 2))
        F.append(np.arange(keep.sum() * 3).reshape(-1, 3))
        base = keep.sum() * 3
        for fi in np.where(mixed)[0]:
            idx = mesh.faces[fi]
            poly = []  # Sutherland-Hodgman clip of the triangle against f > 0, keeping winding
            for a in range(3):
                b = (a + 1) % 3
                va, vb = idx[a], idx[b]
                sa, sb = fv[va], fv[vb]
                if sa > 0:
                    poly.append((va, vb, 0.0))
                if (sa > 0) != (sb > 0):
                    poly.append((va, vb, sa / (sa - sb)))
            pts = np.array([mesh.vertices[a] + t * (mesh.vertices[b] - mesh.vertices[a]) for a, b, t in poly])
            for j in range(1, len(pts) - 1):  # fan
                P.append(pts[[0, j, j + 1]])
                if uv is not None:
                    U.append(np.array([uv[a] + t * (uv[b] - uv[a]) for a, b, t in (poly[0], poly[j], poly[j + 1])]))
                F.append(np.array([[base, base + 1, base + 2]]))
                base += 3
        if base == 0:
            out.append(None)
            continue
        V, Fc = np.vstack(P), np.vstack(F)
        if uv is not None:
            vis = trimesh.visual.TextureVisuals(uv=np.vstack(U), material=mesh.visual.material)
            m = trimesh.Trimesh(vertices=V, faces=Fc, visual=vis, process=False)
        else:
            m = trimesh.Trimesh(vertices=V, faces=Fc, process=False)
        out.append(m)
    return out


WARP_ITERS = 300   # 2026-12-22 (user: parts spill outside my outlines; a comb tine lands on the handle): demons registration
WARP_SIGMA = 3.0   # of the photo outline onto the mesh's projected outline (256 grid); smoothing of the displacement field
WARP_MAX_IOU = 0.82  # ... and only when the rigid fit is poor (the knife at 0.88 lost its bolster to the warp)
WARP_MIN_GAIN = float(os.environ.get("RTP_WARP_MIN_GAIN", 0.01))  # used only if it raises the outline IoU by at least this much


def outline_warp(mesh, view, mask):
    """dense 2D displacement (photo pixels) taking each point of the mesh's projection to where the same part of the
    object is in the photo: the rigid camera fit leaves the outlines a little apart where the reconstruction differs
    from the photo (half a tine, a stretched compartment), and the regions were drawn on the photo. Demons registration
    of the photo's (blurred) silhouette onto the projection's, with a Gaussian-smoothed field. Returns a function
    xy (photo pixel coords of projected points) -> xy in the photo, and the IoU before / after."""
    import trimesh
    from PIL import Image
    from scipy import ndimage
    H, W = mask.shape
    f = N / max(H, W)
    h, w = int(round(H * f)), int(round(W * f))
    P = np.asarray(Image.fromarray(mask).resize((w, h), Image.NEAREST)).astype(float)
    pts = trimesh.sample.sample_surface(mesh, 60000, seed=2)[0]
    xy, _ = pf.project(pts, view["R"], view["s"], view["t"])
    M = pf.splat(xy * f, (h, w)).astype(float)
    Ms, Ps = ndimage.gaussian_filter(M, 1.5), ndimage.gaussian_filter(P, 1.5)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    uy, ux = np.zeros((h, w)), np.zeros((h, w))
    warp = lambda img, a, b: ndimage.map_coordinates(img, [yy + a, xx + b], order=1, mode="constant")  # noqa: E731
    for _ in range(WARP_ITERS):
        Pw = warp(Ps, uy, ux)
        gy, gx = np.gradient(Pw)
        diff = Pw - Ms
        den = gx ** 2 + gy ** 2 + diff ** 2 + 1e-6
        uy = ndimage.gaussian_filter(uy - diff * gy / den, WARP_SIGMA)
        ux = ndimage.gaussian_filter(ux - diff * gx / den, WARP_SIGMA)
    iou = lambda a: float(((a > 0.5) & (M > 0.5)).sum() / max(((a > 0.5) | (M > 0.5)).sum(), 1))  # noqa: E731
    before, after = iou(P), iou(warp(P, uy, ux))

    def apply(q):
        gx_, gy_ = q[:, 0] * f, q[:, 1] * f
        dy = ndimage.map_coordinates(uy, [gy_, gx_], order=1, mode="nearest")
        dx = ndimage.map_coordinates(ux, [gy_, gx_], order=1, mode="nearest")
        return np.stack([q[:, 0] + dx / f, q[:, 1] + dy / f], 1)
    return apply, before, after


def interpret(regions, photo_path, front=()):
    """label grid (N x N, -1 = background) by the page's rule; regions named in `front` are drawn last, in that order,
    so they win where they overlap others (2026-12-29: the watering can's hose runs in front of the larger handle)"""
    from PIL import Image, ImageDraw
    small = np.asarray(Image.open(photo_path).convert("RGB").resize((N, N), Image.BILINEAR)).astype(int)
    sil = small.min(-1) < 235
    masks = []
    for r in regions:
        im = Image.new("L", (N, N), 0)
        ImageDraw.Draw(im).polygon([(x * N, y * N) for x, y in r["points"]], fill=255)
        masks.append((np.asarray(im) > 127) & sil)
    label = np.full((N, N), -1, int)
    order = sorted(range(len(masks)), key=lambda k: -masks[k].sum())  # largest first, smaller ones overwrite
    names = [r["name"] for r in regions]
    order = [k for k in order if names[k] not in front] + [names.index(n) for n in front if n in names]
    for k in order:
        label[masks[k]] = k
    for inside_only in (True, False):
        q = deque(zip(*np.where(label >= 0)))
        while q:
            y, x = q.popleft()
            for yy, xx in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)):
                if 0 <= yy < N and 0 <= xx < N and label[yy, xx] < 0 and (sil[yy, xx] or not inside_only):
                    label[yy, xx] = label[y, x]
                    q.append((yy, xx))
    label[~sil] = -1
    return label


def cap_openings(m, source_boundary=None, src=None):
    """2026-12-19 (user: sub-parts should not be hollow unless they really are): close the holes the cutting left. Each
    boundary loop of the part (found on positions, so texture seams do not count) that is small relative to the part
    (CAP_MAX_SHARE of its bounding-box diagonal) is closed with a fan of triangles from its centre, coloured from its
    rim; larger openings (a can's fill opening, a bowl's mouth) are left as they are."""
    import networkx as nx
    import trimesh
    if m is None or not len(m.faces):
        return m
    uniq, first, inv = np.unique(np.round(m.vertices, 6), axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    fm = inv[m.faces]
    e = np.sort(np.vstack([fm[:, [0, 1]], fm[:, [1, 2]], fm[:, [2, 0]]]), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    g = nx.Graph()
    g.add_edges_from(map(tuple, ue[cnt == 1]))
    # surface normal (times length) beside each open edge
    fn = np.cross(uniq[fm[:, 1]] - uniq[fm[:, 0]], uniq[fm[:, 2]] - uniq[fm[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-15)
    side = {}
    for f, tri3 in enumerate(fm):
        for x, y in ((0, 1), (1, 2), (2, 0)):
            side[(min(tri3[x], tri3[y]), max(tri3[x], tri3[y]))] = (f, tri3[x], tri3[y])
    diag = float(np.linalg.norm(m.extents))
    centre = m.vertices.mean(0)
    uv = getattr(m.visual, "uv", None)
    P, U, F, base = [], [], [], 0
    for comp in nx.connected_components(g):
        sub = g.subgraph(comp)
        if len(comp) < 3 or any(d != 2 for _, d in sub.degree()):
            continue  # not a simple loop
        loop = [n for n, _ in nx.find_cycle(sub)]
        pts = uniq[loop]
        if CAP_MAX_SHARE is not None and np.linalg.norm(np.ptp(pts, 0)) > CAP_MAX_SHARE * diag:
            continue  # a large opening: a real one
        if source_boundary is not None and len(pts) and \
                (source_boundary.query(pts)[0] < 1e-5).mean() > 0.5:
            continue  # an opening the source mesh already had: a real one
        n_loop = len(loop)
        nxt = np.roll(pts, -1, 0)
        ln = np.linalg.norm(nxt - pts, axis=1)
        nb = np.array([fn[side[(min(a, b), max(a, b))][0]] for a, b in zip(loop, loop[1:] + loop[:1])])
        rings, c = cut.cap_rings(pts, (nb * ln[:, None]).sum(0) / max(ln.sum(), 1e-12), src) if src is not None else ([], pts.mean(0))
        layers = [pts] + rings
        tri = []
        for q in range(len(layers) - 1):
            for i in range(n_loop):
                a, b = q * n_loop + i, q * n_loop + (i + 1) % n_loop
                tri += [(a, b, b + n_loop), (a, b + n_loop, a + n_loop)]
        last, tip = (len(layers) - 1) * n_loop, len(layers) * n_loop
        tri += [(last + i, last + (i + 1) % n_loop, tip) for i in range(n_loop)]
        # wind against the neighbouring faces: they run a -> b along an open edge, the cap must run b -> a
        _, a0, b0 = side[(min(loop[0], loop[1]), max(loop[0], loop[1]))]
        if (a0, b0) == (loop[0], loop[1]):
            tri = [(a, k, b) for a, b, k in tri]
        P.append(np.vstack(layers + [c[None]]))
        if uv is not None:
            rim = uv[first[loop]]
            U.append(np.vstack([rim] * len(layers) + [rim[np.argmin(np.linalg.norm(pts - c, axis=1))]]))
        F.append(np.array(tri) + base)
        base += len(P[-1])
    if not P:
        return m
    if uv is not None:
        cap = trimesh.Trimesh(vertices=np.vstack(P), faces=np.vstack(F), process=False,
                              visual=trimesh.visual.TextureVisuals(uv=np.vstack(U), material=m.visual.material))
        V = np.vstack([m.vertices, cap.vertices])
        Fc = np.vstack([m.faces, cap.faces + len(m.vertices)])
        vis = trimesh.visual.TextureVisuals(uv=np.vstack([uv, np.vstack(U)]), material=m.visual.material)
        return trimesh.Trimesh(vertices=V, faces=Fc, visual=vis, process=False)
    return trimesh.util.concatenate([m, trimesh.Trimesh(vertices=np.vstack(P), faces=np.vstack(F), process=False)])


def main():
    import time
    t0 = time.time()
    tick = lambda what: print(f"  [{time.time() - t0:5.1f}s] {what}", flush=True)  # noqa: E731
    import trimesh
    from PIL import Image
    from scipy.spatial import cKDTree
    reg = json.load(open(sys.argv[1]))
    reg = reg.get("results", reg)  # a sheet row's results, or the downloaded file
    asset = sys.argv[2] if len(sys.argv) > 2 else f"review/{reg.get('item') or reg['object'] + '__original__0'}"
    d, mesh_path, photo, _ = pf.asset_paths(asset)
    out = os.environ.get("RTP_OUT") or os.path.join(d, "user_parts")  # RTP_OUT: test output elsewhere
    os.makedirs(out, exist_ok=True)
    regions = reg["regions"]
    names = [r["name"] for r in regions]

    # user_parts/front.json (optional): ["region name", ...] drawn in front of the others, overriding the page's rule
    fp = os.path.join(d, "user_parts", "front.json")
    front = json.load(open(fp)) if os.path.isfile(fp) else []
    if front:
        print(f"in front: {', '.join(front)}", flush=True)
    lab2d = interpret(regions, photo, front)
    pal = np.array([[230, 25, 75], [60, 180, 75], [67, 99, 216], [245, 130, 49], [145, 30, 180], [66, 212, 244],
                    [240, 50, 230], [154, 99, 36]])
    vis_img = np.full((N, N, 3), 255, np.uint8)
    vis_img[lab2d >= 0] = pal[lab2d[lab2d >= 0] % len(pal)]
    Image.fromarray(vis_img).resize((512, 512), Image.NEAREST).save(os.path.join(out, "labels_2d.png"))

    whole = trimesh.load(mesh_path, force="mesh")
    mask, rgb = pf.photo_mask(photo)
    view = pf.fit_view(whole, mask, rgb)
    tick("camera fit")
    print(f"mesh fit: IoU {view['iou']:.2f}", flush=True)
    H, W = mask.shape
    full = np.asarray(Image.fromarray((lab2d + 1).astype(np.uint8)).resize((W, H), Image.NEAREST)).astype(int) - 1
    vis, xy, _ = pf.visible_faces(whole, view, (H, W))
    # 2026-12-19: visible faces landing on BACKGROUND (thin parts, e.g. tines, project half a tine off and fall into the
    # gaps) take the nearest labelled PIXEL of the photo, not the nearest labelled face in 3D (often the spine)
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(full < 0, return_distances=False, return_indices=True)
    filled = full[idx[0], idx[1]]

    def lookup(q):
        qx = np.clip(np.round(q[:, 0]).astype(int), 0, W - 1)
        qy = np.clip(np.round(q[:, 1]).astype(int), 0, H - 1)
        return qx, qy, filled[qy, qx]
    xi, yi, labels = lookup(xy)
    warp_fn, iou0, iou1 = outline_warp(whole, view, mask)
    use_warp, why = iou1 >= iou0 + WARP_MIN_GAIN and iou0 < WARP_MAX_IOU, ""
    if iou0 >= WARP_MAX_IOU:
        why = f" (rigid fit already >= {WARP_MAX_IOU})"
    if use_warp:
        wxy = warp_fn(xy)
        wxi, wyi, wl = lookup(wxy)
        n0 = np.bincount(labels[vis], minlength=len(regions))
        n1 = np.bincount(wl[vis], minlength=len(regions))
        lost = [regions[k]["name"] for k in range(len(regions)) if n0[k] >= 0.01 * vis.sum() and n1[k] < 0.25 * n0[k]]
        if lost:  # 2026-12-22: on the well-fitted knife the warp shifted the thin bolster band out of existence
            use_warp, why = False, f" (it would lose {', '.join(lost)})"
        else:
            xy, xi, yi, labels = wxy, wxi, wyi, wl
    print(f"outline warp: IoU {iou0:.3f} -> {iou1:.3f} ({'used' if use_warp else 'not used'}{why})", flush=True)
    tick("outline warp")
    on_bg = full[yi, xi] < 0
    # facing the camera too (2026-12-29): the z-buffer's tolerance let the back of thin parts through, which then took the
    # labels of what is drawn in front (the tape measure on the back of the peeler)
    front_vis = vis & (whole.face_normals @ np.asarray(view["R"])[2] > 0.05)
    ok = vis & (labels >= 0)  # visible faces (now all labelled); hidden ones from the nearest of those
    cen = whole.triangles_center
    _, nn = cKDTree(cen[ok]).query(cen[~ok])
    labels[~ok] = labels[ok][nn]
    ok &= front_vis  # the back of thin parts keeps the label drawn over it, but only as a weak hint (cut.HIDDEN_W)
    # confidence: how far inside its outline each face's pixel is from the nearest OTHER part (grid pixels), 0-1;
    # hidden faces get half the confidence of the visible face they copied
    gx = np.clip((xy[:, 0] * N / W).astype(int), 0, N - 1)
    gy = np.clip((xy[:, 1] * N / H).astype(int), 0, N - 1)
    conf = cut.confidence(lab2d, labels, gx, gy, len(regions))
    raw = labels.copy()
    topo, inv = topology(whole)
    from skimage.color import rgb2lab
    colours = rgb2lab(pf.face_colours(whole)[None] / 255.0)[0]  # texture colour per face (Lab)
    labels = cut.solve(topo, raw, conf, ok, on_bg, colours, len(regions))
    print(f"solve moved {(labels != raw).mean():.1%} of the faces", flush=True)
    tick("part labels")
    painted = None
    # front regions (front.json): their visible faces keep the drawn label through the crease / colour cut (2026-12-29: the crease / colour cut gave the watering can's beige hose to the handle)
    # Only their NARROW stretches are locked (what a FRONT_OPEN_PX opening removes from the region's 2D mask: the hose's
    # tube, not its reel box), since faces near a wide region's outline are as often the body behind it.
    locked = np.zeros(len(raw), bool)
    for k in [names.index(n) for n in front if n in names]:
        m = lab2d == k
        thin = m & ~ndimage.binary_opening(m, structure=np.ones((2 * FRONT_OPEN_PX + 1,) * 2, bool))
        locked |= ok & ~on_bg & (raw == k) & thin[gy, gx]
    # Relabelled only, not fixed in the smoothing: a long strand like the tube keeps its label there anyway, while stray
    # locked faces of the surface behind it (the fit is never exact) are too small to seed and fold back into that part.
    if locked.any():
        labels[locked] = raw[locked]
        print(f"  front regions keep {locked.mean():.1%} of the faces", flush=True)
    paint_path = os.environ.get("RTP_PAINT") or os.path.join(d, "user_parts", "paint.json")  # RTP_PAINT: tests
    if os.path.isfile(paint_path):
        labels, painted = apply_paint(topo, labels, json.load(open(paint_path)), names)
    src, src_topo, med = whole, topo, float(np.median(topo.edges_unique_length))
    whole, parent = cut.refine_band(whole, topo, inv, labels, cut.FINE_EDGE * med, 2 * med)
    topo, inv = topology(whole)
    labels, colours = labels[parent], colours[parent]
    painted = painted[parent] if painted is not None else None
    weights = cut.flat_necks(topo, labels, cut.smooth(topo, labels, len(regions), med, painted), len(regions), med, colours)
    pieces = smooth_split(whole, topo, inv, weights, len(regions))
    tick("smooth cut curves")
    shares = [float(m.area / src.area) if m is not None else 0.0 for m in pieces]  # of the original surface (caps excluded)
    te = np.sort(np.vstack([topo.faces[:, [0, 1]], topo.faces[:, [1, 2]], topo.faces[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(te, axis=0, return_counts=True)
    bv = np.unique(ue[cnt == 1])
    src_bd = cKDTree(topo.vertices[bv]) if len(bv) else None  # the source mesh's own openings stay open
    pieces = [cap_openings(m, src_bd, (src_topo.triangles, src_topo.face_normals)) for m in pieces]
    tick("caps")

    split, boxes, info = trimesh.Scene(), [], []
    for k, name in enumerate(names):
        m = pieces[k]
        share = shares[k]
        info.append({"part": f"part_{k:02d}", "name": name, "surface_share": round(share, 3)})
        if m is not None:
            split.add_geometry(m, node_name=f"part_{k:02d}", geom_name=f"part_{k:02d}")
            boxes.append(m.bounds)
        print(f"  {name}: {share:.0%} of the surface", flush=True)
    split.export(os.path.join(out, "split.glb"))
    np.save(os.path.join(out, "boxes.npy"), np.array(boxes))
    json.dump([{"name": n} for n in names], open(os.path.join(out, "parts_names.json"), "w"))
    json.dump({"asset": asset, "source": os.path.abspath(sys.argv[1]), "participant": reg.get("participant_id"),
               "saved_at": reg.get("saved_at"), "fit_iou": round(view["iou"], 3),
               "warp_iou": [round(iou0, 3), round(iou1, 3), bool(use_warp)], "parts": info},
              open(os.path.join(out, "parts.json"), "w"), indent=2)
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()

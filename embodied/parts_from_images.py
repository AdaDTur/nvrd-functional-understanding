"""
Named part split from vision-model part images (2026-12-16; inputs from vlm_parts.py in <asset>/vlm_parts/).

  assemble <asset>  (venv_part, CPU) the textured whole-object mesh cut into the NAMED parts: the mesh is fitted to
                    its photo outline (orthographic camera: grid search on silhouette IoU, ties broken by colour, then a
                    chamfer refinement), every visible face is projected into the part map (partmap.png, aligned with
                    the photo) and takes that part's label, hidden faces take the nearest visible face's label
     split_named.glb   one node per named part;  boxes.npy  one 3D box per part (for X-Part)
     parts_named.json  names, colours, surface shares, fit score
<asset> is a folder under embodied/assets/ (e.g. pump_air, review/comb_hair__original__0); the textured whole mesh is
its visual_textured.glb (else visual.glb) and the photo its source image (source.png, or the study image).
(A "mesh each part image separately and re-assemble" step was tried on 2026-12-17 and dropped by the user.)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "affordance-test", "data")
GRID = 160


def asset_paths(asset):
    d = os.path.join(HERE, "assets", asset)
    tex = os.path.join(d, "visual_textured.glb")
    mesh = tex if os.path.isfile(tex) else os.path.join(d, "visual.glb")
    photo = os.path.join(d, "source.png")
    if not os.path.isfile(photo):  # study meshes: review/<id>__<pert>__<k>
        oid, pert, k = os.path.basename(asset).split("__")
        photo = (os.path.join(DATA, oid, f"{oid}.png") if pert == "original" else
                 os.path.join(DATA, oid, "canonical", "canonical.png") if pert == "canonical" else
                 os.path.join(DATA, oid, pert, f"{k}.png"))
    return d, mesh, photo, os.path.join(d, "vlm_parts")


# ---------------------------------------------------------------- camera fit (CPU)
def photo_mask(path, thr=235):
    from PIL import Image
    im = np.asarray(Image.open(path).convert("RGB")).astype(int)
    return im.min(-1) < thr, im


def rot(az, el, roll=0.0):
    a, e, r = np.radians(az), np.radians(el), np.radians(roll)
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return rz @ rx @ ry


def refine_view(mesh, mask, v, n=30000):
    """continuous refinement of (azimuth, elevation, roll, scale, shift) from a grid view, on a smooth chamfer score:
    mean distance of the projected mesh points outside the photo outline + mean distance from the outline's edge to the
    nearest projected point. The grid fit alone left small parts (the pump's nozzles) a few dozen pixels off."""
    import trimesh
    from scipy import ndimage, optimize
    from scipy.spatial import cKDTree
    H, W = mask.shape
    f = 256 / max(H, W)
    from PIL import Image
    small = np.asarray(Image.fromarray(mask).resize((int(W * f), int(H * f)), Image.NEAREST))
    dt_out = ndimage.distance_transform_edt(~small)
    edge = np.argwhere(small & ~ndimage.binary_erosion(small))[:, ::-1].astype(float)
    pts = trimesh.sample.sample_surface(mesh, n, seed=1)[0]

    def cost(x):
        az, el, roll, ls, tx, ty = x
        R = rot(az, el, roll)
        c = pts @ R.T
        p = np.stack([c[:, 0], -c[:, 1]], 1) * (v["s"] * f * np.exp(ls)) + (v["t"] * f + [tx, ty])
        xi = np.clip(np.round(p[:, 0]).astype(int), 0, small.shape[1] - 1)
        yi = np.clip(np.round(p[:, 1]).astype(int), 0, small.shape[0] - 1)
        return dt_out[yi, xi].mean() + cKDTree(p).query(edge)[0].mean()
    x0 = np.array([v["az"], v["el"], 0.0, 0.0, 0.0, 0.0])
    # the grid view's scale / shift were fitted for roll 0 about the projected bbox; rotation and shift are refined
    # jointly from there
    steps = np.array([6, 6, 6, 0.06, 6, 6], float)  # degrees, degrees, degrees, log-scale, px, px (256-px grid)
    simplex = np.vstack([x0] + [x0 + np.eye(6)[k] * steps[k] for k in range(6)])
    res = optimize.minimize(cost, x0, method="Nelder-Mead",
                            options={"xatol": 0.05, "fatol": 0.01, "maxiter": 800, "initial_simplex": simplex})
    az, el, roll, ls, tx, ty = res.x
    R = rot(az, el, roll)
    s_ = v["s"] * np.exp(ls)
    t = v["t"] + np.array([tx, ty]) / f
    return {**v, "R": R, "s": float(s_), "t": t, "az": float(az), "el": float(el), "roll": float(roll),
            "chamfer": round(float(res.fun), 2), "chamfer_before": round(float(cost(x0)), 2)}


def splat(xy, shape):
    """points (pixel coords x, y) -> boolean mask, closed a little"""
    from scipy import ndimage
    m = np.zeros(shape, bool)
    xi, yi = np.round(xy[:, 0]).astype(int), np.round(xy[:, 1]).astype(int)
    ok = (xi >= 0) & (yi >= 0) & (xi < shape[1]) & (yi < shape[0])
    m[yi[ok], xi[ok]] = True
    return ndimage.binary_closing(ndimage.binary_dilation(m, iterations=1), iterations=2)


def project(pts, R, s, t):
    c = pts @ R.T
    return np.stack([c[:, 0] * s + t[0], -c[:, 1] * s + t[1]], 1), c


def fit_views(mesh, mask, n=40000, keep=6):
    """candidate orthographic cameras (R, s, t) taking mesh points to photo pixels, by grid search on silhouette IoU;
    returns the best few (distinct coarse views, each refined), best first. Outlines alone can be ambiguous (the
    air pump matched a view from behind and below), so pick_view() chooses among them by colour."""
    import trimesh
    from PIL import Image
    H, W = mask.shape
    f = GRID / max(H, W)
    small = np.asarray(Image.fromarray(mask).resize((int(W * f), int(H * f)), Image.NEAREST))
    ys, xs = np.where(small)
    bb = np.array([xs.min(), ys.min(), xs.max(), ys.max()], float)
    pts = trimesh.sample.sample_surface(mesh, n, seed=0)[0]

    def score(az, el):
        R = rot(az, el)
        c = pts @ R.T
        p = np.stack([c[:, 0], -c[:, 1]], 1)
        lo, hi = p.min(0), p.max(0)
        s = float(np.mean([(bb[2] - bb[0]) / max(hi[0] - lo[0], 1e-6), (bb[3] - bb[1]) / max(hi[1] - lo[1], 1e-6)]))
        t = (bb[:2] + bb[2:]) / 2 - s * (lo + hi) / 2
        m = splat(p * s + t, small.shape)
        return (m & small).sum() / max((m | small).sum(), 1), R, s, t, az, el
    coarse = sorted((score(a, e) for a in range(-180, 180, 15) for e in range(-75, 76, 15)), key=lambda x: -x[0])[:keep]
    out = []
    for c in coarse:
        a0, e0 = c[4], c[5]
        iou, R, s_, t, a, e = max((score(a, e) for a in np.arange(a0 - 12, a0 + 13, 3)
                                   for e in np.arange(e0 - 12, e0 + 13, 3)), key=lambda x: x[0])
        out.append({"R": R, "s": s_ / f, "t": t / f, "iou": float(iou), "az": float(a), "el": float(e)})
    return sorted(out, key=lambda v: -v["iou"])


def face_colours(mesh):
    """texture colour at each face centre (grey when untextured)"""
    vis = mesh.visual
    try:
        img = np.asarray((getattr(vis.material, "baseColorTexture", None) or vis.material.image).convert("RGB"))
        uv = vis.uv[mesh.faces].mean(1)
        H, W = img.shape[:2]
        x = np.clip((uv[:, 0] % 1) * (W - 1), 0, W - 1).astype(int)
        y = np.clip((1 - uv[:, 1] % 1) * (H - 1), 0, H - 1).astype(int)
        return img[y, x].astype(float)
    except Exception:  # noqa: BLE001
        return np.full((len(mesh.faces), 3), 128.0)


def visible_faces(mesh, view, shape, cell=4):
    """faces nearest the camera in their pixel cell (camera looks along -z of its frame: larger z is closer)"""
    xy, cam = project(mesh.triangles_center, view["R"], view["s"], view["t"])
    gx = np.clip((xy[:, 0] // cell).astype(int), 0, shape[1] // cell)
    gy = np.clip((xy[:, 1] // cell).astype(int), 0, shape[0] // cell)
    key = gy * (shape[1] // cell + 1) + gx
    zmax = np.full(key.max() + 1, -np.inf)
    np.maximum.at(zmax, key, cam[:, 2])
    eps = 0.03 * float(np.ptp(cam[:, 2]) or 1.0)
    return cam[:, 2] >= zmax[key] - eps, xy, cam


def pick_view(mesh, views, photo_rgb, tol=0.04):
    """among outline matches within tol of the best IoU, the one whose visible texture best matches the photo"""
    cols = face_colours(mesh)
    best, best_err = views[0], np.inf
    for v in views:
        if v["iou"] < views[0]["iou"] - tol:
            continue
        vis, xy, _ = visible_faces(mesh, v, photo_rgb.shape[:2])
        xi = np.clip(np.round(xy[vis, 0]).astype(int), 0, photo_rgb.shape[1] - 1)
        yi = np.clip(np.round(xy[vis, 1]).astype(int), 0, photo_rgb.shape[0] - 1)
        err = float(np.abs(photo_rgb[yi, xi] - cols[vis]).mean()) if vis.any() else np.inf
        v["colour_err"] = round(err, 1)
        if err < best_err:
            best, best_err = v, err
    return best


def fit_view(mesh, mask, photo_rgb):
    v = pick_view(mesh, fit_views(mesh, mask), photo_rgb)
    return refine_view(mesh, mask, v)


def label_faces(whole, view, partmap_path, parts):
    """each VISIBLE whole-mesh face -> the part whose colour is at its projected centre in the part map; hidden faces
    take the label of the nearest visible face (3D)"""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from PIL import Image
    pm = np.asarray(Image.open(partmap_path).convert("RGB")).astype(int)
    pal = np.array([[int(p["hex"][i:i + 2], 16) for i in (1, 3, 5)] for p in parts])
    d = ((pm[:, :, None, :] - pal[None, None]) ** 2).sum(-1)
    lab = d.argmin(-1)
    lab[(pm.min(-1) > 225) | (d.min(-1) > 90 ** 2)] = -1  # background / unclear
    # the isolated part images keep each part in place more exactly than the recoloured part map (whose small parts,
    # e.g. the pump's nozzles, came out shifted): where they exist, each pixel takes the SMALLEST isolated part that
    # covers it (a nozzle over the housing behind it, the handle over the shell that includes it)
    iso_dir = os.path.join(os.path.dirname(partmap_path), "isolated")
    masks = [photo_mask(os.path.join(iso_dir, f"{k}.png"))[0] if os.path.isfile(os.path.join(iso_dir, f"{k}.png"))
             else None for k in range(len(parts))]
    if os.environ.get("PARTS_LABEL_FROM_ISOLATED") == "1" and all(m is not None and m.shape == lab.shape for m in masks):
        iso = np.full(lab.shape, -1)
        for k in sorted(range(len(parts)), key=lambda k: -masks[k].sum()):  # largest first, smaller ones overwrite
            iso[masks[k]] = k
        lab = np.where(iso >= 0, iso, lab)
    idx = ndimage.distance_transform_edt(lab < 0, return_distances=False, return_indices=True)
    lab = lab[idx[0], idx[1]]  # unlabelled pixels take the nearest labelled pixel's part
    vis, xy, cam = visible_faces(whole, view, lab.shape)
    xi = np.clip(np.round(xy[:, 0]).astype(int), 0, lab.shape[1] - 1)
    yi = np.clip(np.round(xy[:, 1]).astype(int), 0, lab.shape[0] - 1)
    labels = lab[yi, xi]
    cen = whole.triangles_center
    _, nn = cKDTree(cen[vis]).query(cen[~vis])
    labels[~vis] = labels[vis][nn]
    return labels, cam


def assemble(asset):
    import trimesh
    d, mesh_path, photo, vp = asset_paths(asset)
    parts = json.load(open(os.path.join(vp, "parts.json")))
    whole = trimesh.load(mesh_path, force="mesh")
    wmask, wrgb = photo_mask(photo)
    wv = fit_view(whole, wmask, wrgb)
    print(f"whole mesh fit: IoU {wv['iou']:.2f}, colour error {wv.get('colour_err')} (azimuth {wv['az']:.0f}, "
          f"elevation {wv['el']:.0f})", flush=True)
    labels, wcam = label_faces(whole, wv, os.path.join(vp, "partmap.png"), parts)

    # A: textured whole mesh cut into the named parts, and one 3D box per part
    split, boxes, info = trimesh.Scene(), [], []
    for k, p in enumerate(parts):
        fi = np.where(labels == k)[0]
        rec = {"part": f"part_{k:02d}", "name": p["name"], "colour": p["hex"], "faces_split": int(len(fi)),
               "surface_share": round(float(whole.area_faces[fi].sum() / whole.area), 3)}
        if len(fi):
            sub = whole.submesh([fi], append=True)
            split.add_geometry(sub, node_name=f"part_{k:02d}", geom_name=f"part_{k:02d}")
            boxes.append(sub.bounds)
        info.append(rec)
    split.export(os.path.join(vp, "split_named.glb"))
    np.save(os.path.join(vp, "boxes.npy"), np.array(boxes))

    json.dump({"asset": asset, "whole_fit_iou": round(wv["iou"], 3), "view": {"az": wv["az"], "el": wv["el"]},
               "parts": info}, open(os.path.join(vp, "parts_named.json"), "w"), indent=2)
    print(f"-> {vp}", flush=True)


if __name__ == "__main__":
    {"assemble": assemble}[sys.argv[1]](sys.argv[2])

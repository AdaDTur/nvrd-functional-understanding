"""
Part labels and cut curves from the projected outlines, in one solve (2026-12-29, user: part edges still choppy, and some
parts wrongly partitioned). Used by regions_to_parts.py in place of its crease cut, thin-piece and random-walker steps:
those moved faces the outline had right (the lemon squeezer, the tape measure) and left weights that jumped from 0 to 1
inside one triangle, so the clipped edge ran through triangle edge midpoints and zigzagged.
  solve        part per face: the outline decides away from the drawn line, colour and creases near it
  refine_band  smaller triangles along the cuts
  smooth       the cuts as smooth curves, every part keeping its area; flat_necks: flat cuts across same-colour necks
  cap_rings    closing surfaces
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

CONF_PX = 5.0      # outline trusted fully this many 256-grid pixels inside it
OUTLINE_W = 1.0    # pull towards the outline's part at full confidence (visible faces)
HIDDEN_W = 0.1  # same for faces the photo does not show (they only copy the nearest visible face)
COLOUR_W = 0.5     # pull towards the part whose colours match, where the outline is not confident
COLOUR_TAU = 9.0   # Lab
COLOUR_SEP = 25.0    # Lab: colour only decides between parts whose typical colours differ by this much
COLOUR_REACH = 0.05  # only parts with confident faces this close (share of the diagonal) compete on colour
CREASE = 1.5       # how much a concave crease slows the spread of labels
SMOOTH_EDGES = 3.0   # radius of the final curve smoothing, in median edge lengths
SMOOTH_ROUNDS = 4
ISLAND = 0.08      # a separate piece below this share of its part joins its neighbour ...
RECOLOUR_OPEN = 0.35  # see recolour
STARK = 50.0  # Lab, see recolour
HIDDEN_ISLAND = 0.35  # the same for a piece the photo does not show at all
FINE_EDGE = 0.6       # triangle edges near a boundary are split down to this share of the median edge length
ISLAND_SEEN = 0.5  # ... unless this share of it is confidently inside the part's own outline


def cot_laplacian(topo):
    V, F = topo.vertices, topo.faces
    I, J, K = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = V[F[:, a]] - V[F[:, c]], V[F[:, b]] - V[F[:, c]]
        cot = (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12)
        I.append(F[:, a]); J.append(F[:, b]); K.append(np.clip(cot, 0.05, 5.0) / 2)  # never negative: keeps every solve a true average
    I, J, K = map(np.concatenate, (I, J, K))
    n = len(V)
    W = sp.coo_matrix((np.r_[K, K], (np.r_[I, J], np.r_[J, I])), shape=(n, n)).tocsr()
    m = np.zeros(n)
    for c in range(3):
        np.add.at(m, F[:, c], topo.area_faces / 3)
    return W, np.maximum(m, 1e-12)


def lap(W):
    return sp.diags(np.asarray(W.sum(1)).ravel()) - W


def face_to_vertex(topo, X, w):
    out, s = np.zeros((len(topo.vertices), X.shape[1])), np.zeros(len(topo.vertices))
    for c in range(3):
        np.add.at(out, topo.faces[:, c], X * w[:, None])
        np.add.at(s, topo.faces[:, c], w)
    return out, s


def colour_match(topo, colours, raw, sure, n, far=False):
    """per face: share of each nearby part's own colours that look like this face's colour; and how decisive that is.
    far: look further for candidate parts (hidden faces: the far side of a thick part)"""
    rng, cen = np.random.default_rng(0), topo.triangles_center
    reach = COLOUR_REACH * (5 if far else 1) * np.linalg.norm(topo.extents)  # hidden faces: the far side of a thick part
    D = np.zeros((len(raw), n))
    S, near = {}, {}
    for k in range(n):
        idx = np.where(sure & (raw == k))[0]
        if len(idx) >= 5:
            near[k] = cKDTree(cen[idx]).query(cen)[0] < reach
            S[k] = rng.choice(idx, min(400, len(idx)), replace=False)
    dens = lambda c, s: np.exp(-((c[:, None] - colours[s][None]) ** 2).sum(-1) / (2 * COLOUR_TAU ** 2)) @ (  # noqa: E731
        topo.area_faces[s] / topo.area_faces[s].sum())
    med = {k: np.median(colours[s], 0) for k, s in S.items()}
    apart = {(j, k): np.linalg.norm(med[j] - med[k]) > COLOUR_SEP for j in S for k in S}
    keep = {}
    for k, s in S.items():  # colours a touching part explains far better are not this part's (what shows through a slot)
        own = dens(colours[s], s)
        oth = np.max([dens(colours[s], S[j]) * near[j][s] for j in S if apart[j, k]] + [np.zeros(len(s))], 0)
        good = oth < 2 * own
        keep[k] = s[good] if good.sum() >= 5 else s
    for k, s in keep.items():
        D[near[k], k] = dens(colours[near[k]], s)
    D = np.stack([np.max([D[:, k]] + [D[:, j] * (D[:, k] > 0) for j in S if j != k and k in S and not apart[j, k]], 0)
                  for k in range(n)], 1)  # parts of the same colour tie, so colour says nothing between them
    q = (D + 0.02 * (D > 0)) / np.maximum((D + 0.02 * (D > 0)).sum(1, keepdims=True), 1e-9)
    top = np.sort(q, 1)
    return q, (top[:, -1] - top[:, -2]) if n > 1 else np.zeros(len(raw))


def islands(topo, lab, n, support, vis):
    """small separate pieces of a part join the part around them, unless the outline really shows them there
    (a comb's tines are all small separate pieces). support: the outline's part where it is fairly confident, else -1"""
    a, b = topo.face_adjacency.T
    area = topo.area_faces
    for _ in range(3):
        same = lab[a] == lab[b]
        nf = len(lab)
        nc, comp = sp.csgraph.connected_components(sp.coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(nf, nf)), directed=False)
        ca = np.bincount(comp, area, nc)
        cl = np.zeros(nc, int); cl[comp] = lab
        part = np.bincount(lab, area, n)
        big = np.zeros(n); np.maximum.at(big, cl, ca)
        cv = np.bincount(comp, area * vis, nc)
        seen = np.where(cv > 0.1 * ca, np.bincount(comp, area * (support == lab), nc) / np.maximum(cv, 1e-12), 0)
        border = np.zeros((nc, n))
        el = np.linalg.norm(topo.vertices[topo.face_adjacency_edges[:, 0]] - topo.vertices[topo.face_adjacency_edges[:, 1]], axis=1)
        d = ~same
        np.add.at(border, (comp[a[d]], lab[b[d]]), el[d]); np.add.at(border, (comp[b[d]], lab[a[d]]), el[d])
        move = (ca < np.where(seen < 0.02, HIDDEN_ISLAND, ISLAND) * part[cl]) & (ca < big[cl]) & (seen < ISLAND_SEEN) & (border.sum(1) > 0)
        # tiny specks go unless the outline is quite sure
        move |= (ca < 0.01 * part[cl]) & (ca < 0.1 * big[cl]) & (seen < 0.8) & (border.sum(1) > 0)
        if not move.any():
            break
        tgt = np.where(move, border.argmax(1), cl)
        lab = tgt[comp]
    return lab


def confidence(lab2d, raw, gx, gy, n):
    """0-1 per face: how far inside its drawn region its pixel is, relative to how wide the region is around there, so a
    narrow strand or a small pin has a confident core too"""
    from scipy import ndimage
    conf = np.zeros(len(raw))
    for k in range(n):
        own = lab2d == k
        other = (lab2d >= 0) & ~own
        if not own.any():
            continue
        dk = ndimage.distance_transform_edt(~other) if other.any() else np.full(lab2d.shape, 99.0)
        width = ndimage.maximum_filter(np.where(own, dk, 0), size=2 * int(CONF_PX) + 3)
        sel = raw == k
        conf[sel] = np.clip(dk[gy[sel], gx[sel]] / np.clip(0.6 * width[gy[sel], gx[sel]], 1.0, CONF_PX), 0, 1)
    return conf ** 2


def recolour(topo, lab, q, n, support, vis, colours):
    """a stretch of part k in another part j's colours that opens onto j belongs to j (the peeler's orange arm behind the
    blade); one enclosed by k stays (the orange pad on the scissors),
    and so does one the photo shows inside k's outline, unless its colour is nothing like k's (STARK: orange on steel)"""
    a, b = topo.face_adjacency.T
    el = np.linalg.norm(topo.vertices[topo.face_adjacency_edges[:, 0]] - topo.vertices[topo.face_adjacency_edges[:, 1]], axis=1)
    area, nf = topo.area_faces, len(lab)
    best = q.argmax(1)
    odd = (best != lab) & (q.max(1) > 0.8)
    e = odd[a] & odd[b] & (lab[a] == lab[b]) & (best[a] == best[b])
    nc, comp = sp.csgraph.connected_components(sp.coo_matrix((np.ones(e.sum()), (a[e], b[e])), shape=(nf, nf)), directed=False)
    ca = np.bincount(comp, area, nc)
    own, to = np.zeros(nc), np.zeros(nc)
    for x, y in ((a, b), (b, a)):
        d = odd[x] & (comp[x] != comp[y])
        np.add.at(own, comp[x[d]], el[d] * (lab[y[d]] == lab[x[d]]))
        np.add.at(to, comp[x[d]], el[d] * (lab[y[d]] == best[x[d]]))
    part = np.bincount(lab, area, n)
    cv = np.bincount(comp, area * vis, nc)
    drawn = np.bincount(comp, area * (support == lab), nc) > np.maximum(0.5 * cv, 0.2 * ca)
    med = np.array([np.median(colours[support == k], 0) if (support == k).any() else [0.0] * 3 for k in range(n)])
    stark = np.bincount(comp, area * np.linalg.norm(colours - med[lab], axis=1), nc) / np.maximum(ca, 1e-12) > STARK
    f = odd & (~drawn | stark)[comp] & (to[comp] > RECOLOUR_OPEN * (own + to)[comp]) & (ca[comp] < 0.6 * part[lab])
    return np.where(f, best, lab)


def refine_band(mesh, topo, inv, lab, target, reach):
    """split the edges longer than target within reach of a part boundary (conforming, texture coordinates interpolated),
    so the cut curve is not limited by the big triangles on flat areas. Returns mesh, parent face per new face."""
    import trimesh
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    uv = getattr(mesh.visual, "uv", None)
    inv = inv.copy(); P = topo.vertices.copy()
    parent = np.arange(len(F))
    a, b = topo.face_adjacency.T
    d = lab[a] != lab[b]
    if not d.any():
        return mesh, parent
    seam = topo.vertices[topo.face_adjacency_edges[d]]
    k = np.maximum(np.ceil(np.linalg.norm(seam[:, 1] - seam[:, 0], axis=1) / target).astype(int), 1)
    pts = np.vstack([s[0] + (s[1] - s[0]) * np.linspace(0, 1, m + 1)[:, None] for s, m in zip(seam, k)])
    tree = cKDTree(pts)
    for _ in range(6):
        T = inv[F]
        e = np.sort(np.stack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], 1), 2)  # (f, 3, 2) merged ids
        L = np.linalg.norm(P[e[..., 0]] - P[e[..., 1]], axis=2)
        near = tree.query(P[T].mean(1))[0] < reach + L.max(1)
        ids = e[..., 0].astype(np.int64) * len(P) + e[..., 1]
        ue, ei = np.unique(ids, return_inverse=True); ei = ei.reshape(ids.shape)
        # only a triangle's longest long edge, plus whatever its neighbours split: keeps the triangles well shaped
        flag = np.zeros(len(ue), bool)
        flag[ei[(L > target) & near[:, None] & (L > 0.75 * L.max(1, keepdims=True))]] = True
        if not flag.any():
            break
        mid_id = np.full(len(ue), -1); mid_id[flag] = len(P) + np.arange(flag.sum())
        P = np.vstack([P, (P[ue[flag] // len(P)] + P[ue[flag] % len(P)]) / 2])
        # midpoints on the textured mesh: one per (original edge)
        nv = len(V)
        eo = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), 2)
        fl = flag[ei]
        io = eo[..., 0].astype(np.int64) * nv + eo[..., 1]
        uo, first, oi = np.unique(io[fl], return_index=True, return_inverse=True)
        M = np.full(ids.shape, -1); M[fl] = nv + oi.reshape(-1)
        V = np.vstack([V, (V[uo // nv] + V[uo % nv]) / 2])
        if uv is not None:
            uv = np.vstack([uv, (uv[uo // nv] + uv[uo % nv]) / 2])
        inv = np.r_[inv, mid_id[ei][fl][first]]
        cnt = fl.sum(1)
        out, par = [F[cnt == 0]], [parent[cnt == 0]]
        for r in range(3):  # one split edge: r = that edge (v_r, v_r+1)
            x, y, z = F[:, r], F[:, (r + 1) % 3], F[:, (r + 2) % 3]
            m0, m1, m2 = M[:, r], M[:, (r + 1) % 3], M[:, (r + 2) % 3]
            s1 = (cnt == 1) & fl[:, r]
            out += [np.stack([x, m0, z], 1)[s1], np.stack([m0, y, z], 1)[s1]]; par += [parent[s1]] * 2
            s2 = (cnt == 2) & ~fl[:, r]  # the two edges meeting at z are split
            out += [np.stack([m1, z, m2], 1)[s2], np.stack([x, y, m1], 1)[s2], np.stack([x, m1, m2], 1)[s2]]; par += [parent[s2]] * 3
        s3 = cnt == 3
        out += [np.stack([F[:, 0], M[:, 0], M[:, 2]], 1)[s3], np.stack([M[:, 0], F[:, 1], M[:, 1]], 1)[s3],
                np.stack([M[:, 2], M[:, 1], F[:, 2]], 1)[s3], M[s3]]
        par += [parent[s3]] * 4
        F, parent = np.vstack(out), np.concatenate(par)
    vis = trimesh.visual.TextureVisuals(uv=uv, material=mesh.visual.material) if uv is not None else None
    return trimesh.Trimesh(vertices=V, faces=F, visual=vis, process=False), parent


def solve(topo, raw, conf, ok, on_bg, colours, n, paint=None):
    """part per face. conf: confidence()"""
    Wc, m = cot_laplacian(topo)
    med = np.median(topo.edges_unique_length)
    vis = ok & ~on_bg
    sure = vis & (conf >= 1)
    P = np.eye(n)[raw]
    w = np.where(vis, OUTLINE_W * np.where(sure, 1, conf), HIDDEN_W) + 1e-4
    q, dec = colour_match(topo, colours, raw, sure, n)
    qh, dech = colour_match(topo, colours, raw, sure, n, far=True)
    q, dec = np.where(vis[:, None], q, qh), np.where(vis, dec, dech ** 2)
    wc = COLOUR_W * dec * np.where(sure, 0, 1)
    A = topo.area_faces
    num, _ = face_to_vertex(topo, P * w[:, None] + q * wc[:, None], A / 3)
    den, _ = face_to_vertex(topo, (w + wc)[:, None], A / 3)
    # creases: spread slowly across concave edges
    ang, cvx = topo.face_adjacency_angles, topo.face_adjacency_convex
    e = topo.face_adjacency_edges
    s = np.exp(-CREASE * np.where(cvx, 0, np.clip(ang / 0.6, 0, 2)))
    S = sp.coo_matrix((np.r_[s, s] - 1, (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=Wc.shape).tocsr()
    Wk = Wc + Wc.multiply(S)
    reach = (1.2 * med) ** 2
    U = splu((reach * lap(Wk) + sp.diags(den[:, 0])).tocsc()).solve(num)
    lab = U[topo.faces].mean(1).argmax(1)
    support = np.where(vis & (conf > 0.3), raw, -1)
    lab = islands(topo, recolour(topo, lab, q, n, support, vis, colours), n, support, vis)
    if paint is not None:
        lab = np.where(paint >= 0, paint, lab)
    return lab


def smooth(topo, lab, n, med, paint=None):
    """diffuse the parts' indicators and re-threshold, a few times: the equal-weight curves shorten and straighten like
    a stretched string. Offsets keep every part's area, so small parts do not shrink away. The weights cross zero over
    several triangles, never inside one, which is what keeps the clipped edge from stair-stepping."""
    Wc, m = cot_laplacian(topo)
    num, den = face_to_vertex(topo, np.eye(n)[lab], topo.area_faces)
    U = num / np.maximum(den, 1e-12)[:, None]
    target = np.bincount(lab, topo.area_faces, n)
    # smoothing radius, smaller around small pieces (a pin or a light must not be smoothed away)
    a, b = topo.face_adjacency.T
    same = lab[a] == lab[b]
    nc, comp = sp.csgraph.connected_components(sp.coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(len(lab),) * 2), directed=False)
    size = np.bincount(comp, topo.area_faces, nc)
    rad = np.full(len(m), SMOOTH_EDGES * med)
    for c in np.where(0.25 * np.sqrt(size / np.pi) < SMOOTH_EDGES * med)[0]:
        rc = 0.25 * np.sqrt(size[c] / np.pi)
        near = cKDTree(topo.triangles_center[comp == c]).query(topo.vertices)[0] < 4 * rc
        rad[near] = np.minimum(rad[near], max(rc, 0.3 * med))
    C = Wc.tocoo()
    Wr = sp.coo_matrix((C.data * np.minimum(rad[C.row], rad[C.col]) ** 2 / 2, (C.row, C.col)), shape=C.shape).tocsr()
    lu = splu((sp.diags(m) + lap(Wr)).tocsc())
    vfix = np.full(len(m), -1)
    if paint is not None:
        for c in range(3):
            vfix[topo.faces[paint >= 0, c]] = paint[paint >= 0]
    for it in range(SMOOTH_ROUNDS):
        U = lu.solve(U * m[:, None])
        off = np.zeros(n)
        for _ in range(40):
            got = np.bincount((U + off).argmax(1), m, n)
            err = (target - got) / np.maximum(target, 1e-12)
            if np.abs(err).max() < 0.01:
                break
            off = np.clip(off + 0.03 * np.clip(err, -1, 1), -0.25, 0.25)
        U = U + off
        if it < SMOOTH_ROUNDS - 1:  # sharpen, keeping the curve where it is
            top = np.partition(U, -2, 1)[:, -2:]
            Z = np.exp((U - top[:, 1:]) / 0.08)
            U = Z / Z.sum(1, keepdims=True)
        if (vfix >= 0).any():
            U[vfix >= 0] = np.eye(n)[vfix[vfix >= 0]]
    return U


def flat_necks(topo, lab, U, n, med, colours):
    """two neighbouring parts of the same colour meeting in a nearly flat ring (a handle's neck): nothing on the surface
    says where the cut goes, so make it the ring's best-fit plane. The weights stay linear in the distance to the plane:
    a steep step would put the cut on triangle edge midpoints and zigzag."""
    a, b = topo.face_adjacency.T
    for p in range(n):
        for q in range(p + 1, n):
            e = ((lab[a] == p) & (lab[b] == q)) | ((lab[a] == q) & (lab[b] == p))
            if e.sum() < 12 or np.linalg.norm(np.median(colours[lab == p], 0) - np.median(colours[lab == q], 0)) > COLOUR_SEP / 3:
                continue
            pts = topo.vertices[topo.face_adjacency_edges[e].ravel()]
            if np.linalg.norm(topo.face_normals[np.r_[a[e], b[e]]].mean(0)) > 0.4:
                continue  # the surface faces one way all round: the foot of a bump, not a neck
            c = pts.mean(0)
            _, sv, vt = np.linalg.svd(pts - c, full_matrices=False)
            sd = (topo.vertices - c) @ vt[2]
            off = np.abs((pts - c) @ vt[2]).max()
            if sv[1] < 0.3 * sv[0] or sv[2] > 0.25 * sv[1] or off > 5 * med:
                continue
            near = cKDTree(pts).query(topo.vertices)[0] < off + 4 * med
            near &= U[:, [p, q]].sum(1) > 0.8
            if sd[near & (U[:, p] > U[:, q])].mean() < 0:
                sd = -sd
            tot, side = U[near][:, [p, q]].sum(1), np.clip(0.5 + sd[near] / (8 * med), 0.02, 0.98)
            U[near, p], U[near, q] = tot * side, tot * (1 - side)
            print(f"  flat cut between parts {p} and {q}", flush=True)
    return U


def surface_hits(tri, nrm, p, d):
    """signed distances t (and whether the surface faces along d) where the lines p + t d meet the triangles; per point
    the front surface nearest to t = 0 and the wall thickness behind it (nan where there is none)"""
    x = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0]); x /= np.linalg.norm(x)
    y = np.cross(d, x)
    T2, p2 = np.stack([tri @ x, tri @ y], -1), np.stack([p @ x, p @ y], -1)
    use = ((T2.max(1) >= p2.min(0)) & (T2.min(1) <= p2.max(0))).all(1)
    T2, h, face = T2[use], (tri @ d)[use], (nrm @ d)[use]
    e1, e2 = T2[:, 1] - T2[:, 0], T2[:, 2] - T2[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    good = np.abs(det) > 1e-16
    T2, h, face, e1, e2, det = T2[good], h[good], face[good], e1[good], e2[good], det[good]
    t0, wall = np.full(len(p), np.nan), np.full(len(p), np.nan)
    for i, q in enumerate(p2):
        r = q - T2[:, 0]
        u = (r[:, 0] * e2[:, 1] - r[:, 1] * e2[:, 0]) / det
        v = (e1[:, 0] * r[:, 1] - e1[:, 1] * r[:, 0]) / det
        k = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        t = h[k, 0] + u[k] * (h[k, 1] - h[k, 0]) + v[k] * (h[k, 2] - h[k, 0]) - p[i] @ d
        front = t[face[k] > 0]
        if len(front):
            t0[i] = front[np.abs(front).argmin()]
            back = t[(face[k] < 0) & (t < t0[i] - 1e-9)]
            wall[i] = t0[i] - back.max() if len(back) else np.inf
    return t0, wall


CAP_DEPTH = 0.25  # a cap under a surface patch sinks this share of the patch's radius, at most 0.4 of the wall


def cap_rings(pts, normal, src):
    """closing surface for a loop: [rings of points towards the centre], centre. Around a neck (surface normals cancel
    out) a flat fan; under a patch lying on a surface (normals agree) a shallow dish inside the wall, so the part has
    some body and its cap does not coincide with the surface it came from."""
    c = pts.mean(0)
    size = np.linalg.norm(normal)
    if size < 0.6:
        return [], c
    d, R = normal / size, np.linalg.norm(pts - c, axis=1).mean()
    fr = [0.15, 0.4, 0.7]
    q = np.vstack([pts + (c - pts) * f for f in fr] + [c[None]])
    s = np.r_[np.repeat(fr, len(pts)), 1.0]
    t0, wall = surface_hits(src[0], src[1], q, d)
    sink = np.minimum(CAP_DEPTH * R * np.sqrt(s), 0.4 * np.nan_to_num(wall, nan=np.inf))
    if np.isnan(t0).any() or np.abs(t0).max() > 0.6 * R:
        return [], c  # no single surface under the loop
    q = q + (t0 - sink)[:, None] * d
    m = len(pts)
    return [q[i * m:(i + 1) * m] for i in range(len(fr))], q[-1]

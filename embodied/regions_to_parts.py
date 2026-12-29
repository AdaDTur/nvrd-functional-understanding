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
3. clean-up on the mesh, so a wobbly hand-drawn boundary becomes a clean part boundary:
     neighbour-majority smoothing (SMOOTH_ITERS rounds over face adjacency), then every connected island of a part
     smaller than ISLAND_SHARE of that part's surface joins the part that surrounds it
4. (2026-12-19, user: the boundaries were choppy; then: use colour too) crease and colour snapping: for each pair of neighbouring parts, a band of
   BAND_RINGS face rings either side of their boundary is re-cut with a minimum cut whose edge costs make concave
   creases (e.g. where tines meet the spine) cheap and smooth or convex surface expensive, so the boundary moves to the
   nearest real joint (or the narrowest point where there is none); where the two parts' colours differ, each face
   also leans to the part whose colour it matches, and cuts along colour edges are cheaper
4b. small patches much thinner in 3D than the rest of their part (shape diameter) join the nearest other part
    (a stray tine on the comb's handle goes to the teeth)
6. caps: the holes the cutting left are closed, unless large for their part (then they are real openings)
5. smooth cut curves: per-vertex part weights from a random walker (random_walker_weights: fixed inside each part,
   harmonic in the band between, damped across concave creases; was neighbour averaging until 2026-12-22); boundary
   triangles are clipped exactly where two parts' weights are equal (positions and texture coordinates interpolated),
   instead of whole triangles going to one part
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

N = 256
SMOOTH_ITERS = 4
ISLAND_SHARE = 0.02
BAND_RINGS = 14
COLOUR_MIN_SEP = 8.0   # 2026-12-22 (user: prioritise colour boundaries) was 15; Lab distance between two parts' typical colours below which colour is ignored (e.g. the comb)
COLOUR_WEIGHT = float(os.environ.get("RTP_COLOUR_WEIGHT", 8.0))    # 2026-12-22 was 3; colour preference per face, in units of a typical edge's cut cost
REGION_WEIGHT = 0.0    # 2026-12-19 (user: prioritise my regioning): cost for moving a face out of the part the
                       # outline gave it, same units, at full confidence
# (0: off. 2026-12-19: 8 and 4 were tried; projected labels near a boundary are too noisy on thin parts, the vote made
# the comb's spine edge ragged and did not fix the canonical comb's end tines; kept for a better 2D-3D alignment)
FRONT_OPEN_PX = 4  # 2026-12-29: front.json regions lock their stretches narrower than ~2x this (256-grid pixels)
REGION_CONF_PX = 3.0   # full confidence this many 256-grid pixels inside the outline from another part; less near it
CONVEX_ETA = 0.1  # convex edges count this much of a concave edge's angle (Katz & Tal style)
SMOOTH_VERTEX = 6  # 2026-12-19 (user: smoother boundaries) was 2
CAP_MAX_SHARE = None  # 2026-12-22 (user: hammer parts still hollow; cut openings were 40-67% of the part): every opening
                      # the CUT made is capped; openings already in the source mesh are left (was: cap only < 0.35)
THIN_RATIO = 0.45   # a patch thinner than this share of its part's typical thickness ...
THIN_MAX_SHARE = 0.10
SIMILAR_THICK = 0.35  # 2026-12-22: see strip_appendages
SIMILAR_GAP = 0.06
PROTRUSION_BORDER = 0.2  # a thin patch touching no other part moves only if at most this share of it borders its part  # ... and smaller than this share of the part's area is a stray piece of another part


def thickness(mesh, proxy_faces=3000):
    """shape diameter per face: distance along the inward normal to the opposite surface. Measured on a simplified
    copy (proxy_faces) and mapped back by nearest face centre: ray casting all 20k faces against each other took
    ~6 minutes without a fast ray engine, the proxy a few seconds."""
    import pymeshlab
    import trimesh
    from scipy.spatial import cKDTree
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    if len(mesh.faces) > proxy_faces:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=proxy_faces, preservenormal=True)
    c = ms.current_mesh()
    px = trimesh.Trimesh(c.vertex_matrix(), c.face_matrix(), process=True)
    trimesh.repair.fix_normals(px)
    n = px.face_normals
    o = px.triangles_center - n * 1e-4
    loc, ray_i, _ = px.ray.intersects_location(o, -n, multiple_hits=False)
    t = np.full(len(px.faces), np.nan)
    t[ray_i] = np.linalg.norm(loc - o[ray_i], axis=1)
    t = np.where(np.isnan(t), np.nanmedian(t), t)
    _, nn = cKDTree(px.triangles_center).query(mesh.triangles_center)
    return t[nn]


def strip_appendages(topo, labels, n_parts):
    """2026-12-19 (user: a comb tine stayed on the handle although the outline put it with the teeth): a thick part
    should not carry thin pieces of another part. Per part, connected patches much thinner in 3D than the part's typical
    thickness (THIN_RATIO) and small (THIN_MAX_SHARE of its area) go to the other part they touch most (if any). A part that is
    thin throughout (the tines) has a low typical thickness, so nothing stands out in it."""
    import networkx as nx
    from scipy.spatial import cKDTree
    t = thickness(topo)
    lab, area, cen = labels.copy(), topo.area_faces, topo.triangles_center
    diag = float(np.linalg.norm(topo.extents))
    for k in range(n_parts):
        part = lab == k
        if not part.any():
            continue
        typical = np.average(t[part], weights=area[part])
        thin = part & (t < THIN_RATIO * typical)
        g = nx.Graph()
        g.add_nodes_from(np.where(thin)[0])
        g.add_edges_from((a, b) for a, b in topo.face_adjacency if thin[a] and thin[b])
        nbrs = {}
        for a_, b_ in topo.face_adjacency:
            nbrs.setdefault(a_, []).append(b_)
            nbrs.setdefault(b_, []).append(a_)
        for comp in nx.connected_components(g):
            comp = np.fromiter(comp, int)
            if area[comp].sum() > THIN_MAX_SHARE * area[part].sum() or len(comp) < 10:
                continue
            # only to a part it actually TOUCHES (2026-12-19: the thin rim of the knife handle's hole went to the blade,
            # the nearest thin part, although it does not touch it)
            touching = [lab[n] for f in comp for n in nbrs.get(f, []) if lab[n] != k]
            if not touching:
                # 2026-12-19: also moving thin patches that touch no other part (if they look like protrusions) put the
                # inside of the knife handle's hole on the blade, so they stay where they are.
                # 2026-12-22 (user: one of the comb's tines is still on the handle): EXCEPT when another part is made of
                # pieces just as thin (within SIMILAR_THICK of the patch's own typical thickness) and lies within
                # SIMILAR_GAP of the object's size: the end tine next to the other tines goes to the teeth
                tp = np.average(t[comp], weights=area[comp])
                best = None
                for j in range(n_parts):
                    pj = lab == j
                    if j == k or not pj.any():
                        continue
                    tj = np.average(t[pj], weights=area[pj])
                    if abs(tj - tp) > SIMILAR_THICK * tp:
                        continue
                    gap = cKDTree(cen[pj]).query(cen[comp])[0].min()
                    if gap < SIMILAR_GAP * diag and (best is None or gap < best[0]):
                        best = (gap, j)
                if best is None:
                    continue
                touching = [best[1]]
            target = np.bincount(touching, minlength=n_parts).argmax()
            lab[comp] = target
            print(f"  thin piece of part {k} ({area[comp].sum() / area[part].sum():.1%} of it) -> part {target}", flush=True)
    return lab


def topology(mesh):
    """faces on vertices merged by position (texture seams duplicate vertices and would cut the connectivity), the
    position-merged mesh, and the original-vertex -> merged-vertex map"""
    import trimesh
    uniq, inv = np.unique(np.round(mesh.vertices, 6), axis=0, return_inverse=True)
    topo = trimesh.Trimesh(vertices=uniq, faces=inv[mesh.faces], process=False)
    return topo, inv.reshape(-1)


def crease_cut(topo, labels, n_parts, colours=None, prior=None, conf=None):
    """re-cut each pair of neighbouring parts inside a band around their boundary, along the cheapest path where
    concave creases are cheap (minimum cut); returns new labels.
    colours (per face, Lab; 2026-12-19, user: no purple handle on the ladle's teal bowl even where the outline strays):
    when the two parts' typical colours differ (> COLOUR_MIN_SEP), each band face also pays for joining the part whose
    colour it does not match, and cuts between faces of different colour are cheaper.
    prior / conf (per face; 2026-12-19, user: prioritise my regioning): the part the hand-drawn outline gave each face and
    how deep inside the outline it is (0-1); moving a face out of it costs REGION_WEIGHT * conf, so the outline decides
    which part a face belongs to and creases / colour only settle the cut near the drawn line"""
    import networkx as nx
    adj, ang, convex = topo.face_adjacency, topo.face_adjacency_angles, topo.face_adjacency_convex
    elen = np.linalg.norm(np.diff(topo.vertices[topo.face_adjacency_edges], axis=1)[:, 0], axis=1)
    d = np.where(convex, CONVEX_ETA, 1.0) * (1 - np.cos(ang))
    cap = elen / (1.0 + d / max(d.mean(), 1e-9))  # small capacity = cheap to cut = along a crease
    nbrs = [[] for _ in range(len(topo.faces))]
    for e, (a, b) in enumerate(adj):
        nbrs[a].append((b, e))
        nbrs[b].append((a, e))
    lab = labels.copy()
    pairs = {tuple(sorted((lab[a], lab[b]))) for a, b in adj if lab[a] != lab[b]}
    for pa, pb in sorted(pairs):
        on = [f for f in range(len(lab)) if lab[f] in (pa, pb) and any(lab[n] == (pb if lab[f] == pa else pa) for n, _ in nbrs[f])]
        dist = {f: 0 for f in on}
        q = deque(on)
        while q:  # rings within the two parts
            f = q.popleft()
            if dist[f] >= BAND_RINGS:
                continue
            for n, _ in nbrs[f]:
                if n not in dist and lab[n] in (pa, pb):
                    dist[n] = dist[f] + 1
                    q.append(n)
        band = set(dist)
        use_colour = False
        if colours is not None:
            outside_a = [f for f in np.where(lab == pa)[0] if f not in band] or list(np.where(lab == pa)[0])
            outside_b = [f for f in np.where(lab == pb)[0] if f not in band] or list(np.where(lab == pb)[0])
            ca, cb = np.median(colours[outside_a], 0), np.median(colours[outside_b], 0)
            sep = float(np.linalg.norm(ca - cb))
            use_colour = sep > COLOUR_MIN_SEP
            unit = float(np.median(cap))
        g = nx.DiGraph()
        outer = set()
        unit_r = float(np.median(cap))

        def add(u, v, c):
            if g.has_edge(u, v):
                g[u][v]["capacity"] = g[u][v].get("capacity", 0.0) + c
            else:
                g.add_edge(u, v, capacity=c)
        for f in band:
            for n, e in nbrs[f]:
                if n in band:
                    c = float(cap[e])
                    if use_colour:  # cheaper to cut between differently coloured faces
                        c *= float(np.exp(-(np.linalg.norm(colours[f] - colours[n]) / (0.5 * sep)) ** 2))
                    g.add_edge(f, n, capacity=c)
            if dist[f] == BAND_RINGS or any(lab[n] not in (pa, pb) or n not in band for n, _ in nbrs[f] if lab[n] == lab[f]):
                # the band's outer layer stays with its part
                g.add_edge("s", f) if lab[f] == pa else g.add_edge(f, "t")
                outer.add(f)
        if use_colour:
            for f in band - outer:  # s side = pa: cutting s->f (f joins pb) costs its mismatch with pb, and vice versa
                da = min(np.linalg.norm(colours[f] - ca) / sep, 2.0)
                db = min(np.linalg.norm(colours[f] - cb) / sep, 2.0)
                add("s", f, COLOUR_WEIGHT * unit * db)
                add(f, "t", COLOUR_WEIGHT * unit * da)
        if prior is not None:
            for f in band - outer:  # the outline's part for this face, weighted by how deep inside the outline it is
                c = REGION_WEIGHT * unit_r * float(conf[f])
                if prior[f] == pa:
                    add("s", f, c)  # cut s->f (f joins pb) costs c
                elif prior[f] == pb:
                    add(f, "t", c)
        if "s" not in g or "t" not in g:
            continue
        _, (side_s, _) = nx.minimum_cut(g, "s", "t")
        for f in band:
            lab[f] = pa if f in side_s else pb
    return lab


RW_SEED_RINGS = 8   # vertices at least this many rings inside a part are fixed to it; the band between is solved
RW_COLOUR = 3.0     # 2026-12-22 (user: follow colour edges): diffusion across an edge whose ends match different
                    # parts' colours is exp(-RW_COLOUR) as easy, so the smooth curve settles onto the colour edge
RW_COLOUR_TAU = 10.0  # Lab: softness of the per-vertex colour -> part match
RW_BETA = 0.0       # how much harder it is to diffuse across a concave crease (higher: boundaries hug creases more).
                    # 2026-12-22: 0 (with 8 rings) gave the smoothest edges; crease snapping already happens in
                    # crease_cut, and pulling the final curve into the many small creases at tine roots made it zigzag


def random_walker_weights(topo, labels, n_parts, colours=None, vfix=None):
    """2026-12-22 (user: boundaries jagged and messy): per-vertex part weights by a random walker on the mesh. Vertices
    RW_SEED_RINGS rings inside a part are fixed to it; the others get the harmonic blend of the fixed ones (sparse
    Laplace solve), with diffusion made hard across concave creases (edge weight exp(-RW_BETA * concavity)). The
    equal-weight line between two parts is then a smooth curve that settles into a crease where there is one."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    nv = len(topo.vertices)
    # vertex -> part when ALL its faces agree; distance (rings) from any disagreeing vertex
    vlab = np.full(nv, -1)
    mixed = np.zeros(nv, bool)
    for c in range(3):
        v = topo.faces[:, c]
        first = vlab[v] < 0
        vlab[v[first]] = labels[first]
        mixed[v[(vlab[v] != labels)]] = True
    e = topo.edges_unique
    dist = np.where(mixed, 0, 10 ** 6)
    for _ in range(RW_SEED_RINGS):
        dist[e[:, 0]] = np.minimum(dist[e[:, 0]], dist[e[:, 1]] + 1)
        dist[e[:, 1]] = np.minimum(dist[e[:, 1]], dist[e[:, 0]] + 1)
    seed = (dist >= RW_SEED_RINGS) & (vlab >= 0)
    if vfix is not None:  # painted vertices (apply_paint) are fixed to their part
        seed |= vfix >= 0
        vlab = np.where(vfix >= 0, vfix, vlab)
    # edge weights: 1, lowered across concave creases
    w = np.ones(len(e))
    key = {tuple(sorted(x)): i for i, x in enumerate(map(tuple, e))}
    ang, convex = topo.face_adjacency_angles, topo.face_adjacency_convex
    d = np.where(convex, CONVEX_ETA, 1.0) * (1 - np.cos(ang))
    d = d / max(d.mean(), 1e-9)
    for (a, b), dd in zip(topo.face_adjacency_edges, d):
        i = key.get((min(a, b), max(a, b)))
        if i is not None:
            w[i] = np.exp(-RW_BETA * dd)
    if colours is not None and RW_COLOUR > 0:
        # per-vertex colour (mean of its faces), soft match to each part's typical colour; parts with similar colours
        # get similar matches, so only real colour edges between differently coloured parts slow the diffusion
        vc = np.zeros((nv, 3))
        cnt = np.zeros(nv)
        for c in range(3):
            np.add.at(vc, topo.faces[:, c], colours)
            np.add.at(cnt, topo.faces[:, c], 1)
        vc /= np.maximum(cnt, 1)[:, None]
        med = np.array([np.median(colours[labels == k], 0) if (labels == k).any() else [1e3] * 3 for k in range(n_parts)])
        d2 = ((vc[:, None, :] - med[None]) ** 2).sum(-1) / RW_COLOUR_TAU ** 2
        # only the parts present within RW_SEED_RINGS rings compete (2026-12-22: on the all-black peeler handle /
        # support junction, specular highlights matched the silver blade's colour and made a ragged cut)
        near = np.zeros((nv, n_parts), bool)
        for c in range(3):
            near[topo.faces[:, c], labels] = True
        for _ in range(RW_SEED_RINGS):
            nxt = near.copy()
            nxt[e[:, 0]] |= near[e[:, 1]]
            nxt[e[:, 1]] |= near[e[:, 0]]
            near = nxt
        d2 = np.where(near, d2, np.inf)
        q = np.exp(-(d2 - d2.min(1, keepdims=True)))
        q /= q.sum(1, keepdims=True)
        w = w * np.exp(-RW_COLOUR * 0.5 * np.abs(q[e[:, 0]] - q[e[:, 1]]).sum(1))
    Wm = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(nv, nv)).tocsr()
    L = sp.diags(np.asarray(Wm.sum(1)).ravel()) - Wm
    U, Sd = np.where(~seed)[0], np.where(seed)[0]
    P = np.zeros((nv, n_parts))
    P[Sd, vlab[Sd]] = 1.0
    if len(U):
        Luu = L[U][:, U].tocsc() + sp.identity(len(U)) * 1e-9
        rhs = -(L[U][:, Sd] @ P[Sd])
        P[U] = splu(Luu).solve(np.asarray(rhs))
    return P


NECK_FLAT = 0.5  # boundary loop thinner (3rd singular value) than this share of its width (2nd) counts as planar enough


def planar_necks(topo, labels, n_parts, colours, W):
    """2026-12-22 (user: the peeler's handle cut is choppy): where two neighbouring parts have the SAME colour, nothing
    on the surface says where the cut goes, and the cut around a neck wobbled about two triangles either side of a plane.
    If their boundary is a loop around a neck (its points spread in two directions, flat in the third: NECK_FLAT), the
    split between the two is made exactly that best-fit plane, inside a ball around the loop."""
    e = topo.edges_unique
    vf = [[] for _ in range(len(topo.vertices))]
    for f, tri in enumerate(topo.faces):
        for v in tri:
            vf[v].append(f)
    V = topo.vertices
    W = W.copy()
    for pa in range(n_parts):
        for pb in range(pa + 1, n_parts):
            ia, ib = labels == pa, labels == pb
            if not ia.any() or not ib.any():
                continue
            if np.linalg.norm(np.median(colours[ia], 0) - np.median(colours[ib], 0)) > COLOUR_MIN_SEP:
                continue
            bv = np.array([v for v in range(len(V)) if {labels[f] for f in vf[v]} >= {pa, pb}])
            if len(bv) < 12:
                continue
            c = V[bv].mean(0)
            _, sv, vt = np.linalg.svd(V[bv] - c, full_matrices=False)
            if os.environ.get("RTP_DEBUG"):
                print(f"  neck {pa}-{pb}: {len(bv)} boundary vertices, spread {np.round(sv, 3)}", flush=True)
            if sv[1] < 0.3 * sv[0] or sv[2] > NECK_FLAT * sv[1]:
                continue  # a line-like boundary (no neck) or not flat
            nrm = vt[2]
            r = 1.5 * np.sqrt(sv[0] ** 2 / len(bv)) * 2  # ~1.5 x the loop's radius
            sd = (V - c) @ nrm
            if np.mean(sd[topo.faces[ia].ravel()][np.linalg.norm(V[topo.faces[ia].ravel()] - c, axis=1) < r]) < 0:
                sd = -sd  # pa on the positive side
            ball = (np.linalg.norm(V - c, axis=1) < r) & (W[:, pa] + W[:, pb] > 0.5)
            tot = W[ball, pa] + W[ball, pb]
            side = 1 / (1 + np.exp(-sd[ball] / (0.25 * np.median(topo.edges_unique_length))))
            new_a, new_b = tot * side, tot * (1 - side)
            win = W.argmax(1)
            Wn = W.copy()
            Wn[ball, pa], Wn[ball, pb] = new_a, new_b
            win_n = Wn.argmax(1)
            if any((win_n == q).sum() < 0.6 * (win == q).sum() for q in (pa, pb)):
                continue  # 2026-12-22: the plane would swallow most of a part (the knife's small slider)
            W = Wn
            print(f"  planar cut between parts {pa} and {pb} (flatness {sv[2] / sv[1]:.2f})", flush=True)
    return W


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
    vfix = np.full(len(topo.vertices), -1)
    for c in range(3):
        sel = painted >= 0
        vfix[topo.faces[sel, c]] = painted[sel]
    print(f"  paint: {(painted >= 0).mean():.1%} of the faces painted ({len(paint.get('strokes', []))} strokes)", flush=True)
    return lab, vfix


def smooth_split(mesh, topo, inv, labels, n_parts, colours=None, vfix=None):
    """per part: whole faces where the part clearly wins, boundary faces clipped at equal weight (smooth curves);
    returns [trimesh] (textured like the source mesh)"""
    import trimesh
    nv = len(topo.vertices)
    W = random_walker_weights(topo, labels, n_parts, colours, vfix)  # was: area-weighted face labels averaged SMOOTH_VERTEX times
    if colours is not None:
        W = planar_necks(topo, labels, n_parts, colours, W)
    if vfix is not None and (vfix >= 0).any():  # painted vertices keep their part
        W[vfix >= 0] = 0.0
        W[vfix >= 0, vfix[vfix >= 0]] = 1.0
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


def clean_labels(mesh, labels, n_parts):
    """neighbour-majority smoothing, then small islands join the surrounding part"""
    import networkx as nx
    adj = mesh.face_adjacency
    nbrs = [[] for _ in range(len(mesh.faces))]
    for a, b in adj:
        nbrs[a].append(b)
        nbrs[b].append(a)
    lab = labels.copy()
    for _ in range(SMOOTH_ITERS):
        new = lab.copy()
        for f, nb in enumerate(nbrs):
            if nb:
                votes = np.bincount(lab[nb + [f]], minlength=n_parts)
                new[f] = votes.argmax() if votes.max() > votes[lab[f]] else lab[f]
        lab = new
    area = mesh.area_faces
    for k in range(n_parts):
        g = nx.Graph()
        fk = np.where(lab == k)[0]
        g.add_nodes_from(fk)
        g.add_edges_from((a, b) for a, b in adj if lab[a] == k and lab[b] == k)
        total = area[fk].sum()
        for comp in nx.connected_components(g):
            comp = np.fromiter(comp, int)
            if area[comp].sum() >= ISLAND_SHARE * total:
                continue
            border = [lab[n] for f in comp for n in nbrs[f] if lab[n] != k]
            if border:
                lab[comp] = np.bincount(border, minlength=n_parts).argmax()
    return lab


def cap_openings(m, source_boundary=None):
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
        c = pts.mean(0)
        n_loop = len(loop)
        tri = [(n_loop, i, (i + 1) % n_loop) for i in range(n_loop)]
        normal = sum(np.cross(pts[i] - c, pts[j] - c) for _, i, j in tri)
        if np.dot(normal, c - centre) < 0:  # face outwards
            tri = [(a, j, i) for a, i, j in tri]
        P.append(np.vstack([pts, c]))
        if uv is not None:
            rim = uv[first[loop]]
            U.append(np.vstack([rim, rim[np.argmin(np.linalg.norm(pts - c, axis=1))]]))
        F.append(np.array(tri) + base)
        base += n_loop + 1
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
    ok = vis & (labels >= 0)  # visible faces (now all labelled); hidden ones from the nearest of those
    cen = whole.triangles_center
    _, nn = cKDTree(cen[ok]).query(cen[~ok])
    labels[~ok] = labels[ok][nn]
    # confidence: how far inside its outline each face's pixel is from the nearest OTHER part (grid pixels), 0-1;
    # hidden faces get half the confidence of the visible face they copied
    gx = np.clip((xy[:, 0] * N / W).astype(int), 0, N - 1)
    gy = np.clip((xy[:, 1] * N / H).astype(int), 0, N - 1)
    conf = np.zeros(len(labels))
    for k in range(len(regions)):
        other = (lab2d >= 0) & (lab2d != k)
        dk = ndimage.distance_transform_edt(~other) if other.any() else np.full((N, N), 99.0)
        sel = ok & (labels == k)
        conf[sel] = np.clip(dk[gy[sel], gx[sel]] / REGION_CONF_PX, 0, 1)
    conf[~ok] = 0.5 * conf[ok][nn]
    conf[ok & on_bg] *= 0.5  # labelled from a neighbouring pixel, not from under the face
    raw = labels.copy()
    topo, inv = topology(whole)
    labels = clean_labels(topo, labels, len(regions))
    print(f"clean-up relabelled {(labels != raw).mean():.1%} of the faces", flush=True)
    before = labels.copy()
    from skimage.color import rgb2lab
    colours = rgb2lab(pf.face_colours(whole)[None] / 255.0)[0]  # texture colour per face (Lab)
    labels = crease_cut(topo, labels, len(regions), colours, prior=raw, conf=conf)
    tick("crease / colour cut")
    labels = strip_appendages(topo, labels, len(regions))
    tick("thin pieces")
    labels = clean_labels(topo, labels, len(regions))
    print(f"crease snapping moved {(labels != before).mean():.1%} of the faces", flush=True)
    vfix = None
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
        labels, pfix = apply_paint(topo, labels, json.load(open(paint_path)), names)
        vfix = pfix
    pieces = smooth_split(whole, topo, inv, labels, len(regions), colours, vfix)
    tick("smooth cut curves")
    shares = [float(m.area / whole.area) if m is not None else 0.0 for m in pieces]  # of the original surface (caps excluded)
    te = np.sort(np.vstack([topo.faces[:, [0, 1]], topo.faces[:, [1, 2]], topo.faces[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(te, axis=0, return_counts=True)
    bv = np.unique(ue[cnt == 1])
    src_bd = cKDTree(topo.vertices[bv]) if len(bv) else None  # the source mesh's own openings stay open
    pieces = [cap_openings(m, src_bd) for m in pieces]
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

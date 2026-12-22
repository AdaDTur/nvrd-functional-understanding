import sys, numpy as np, trimesh, networkx as nx
for item in sys.argv[1:]:
    s = trimesh.load(f"embodied/assets/review/{item}/user_parts/split.glb")
    print(item)
    for name, m in s.geometry.items():
        uniq, inv = np.unique(np.round(m.vertices, 6), axis=0, return_inverse=True)
        fm = inv.reshape(-1)[m.faces]
        e = np.sort(np.vstack([fm[:, [0, 1]], fm[:, [1, 2]], fm[:, [2, 0]]]), axis=1)
        e = e[e[:, 0] != e[:, 1]]
        ue, cnt = np.unique(e, axis=0, return_counts=True)
        g = nx.Graph(); g.add_edges_from(map(tuple, ue[cnt == 1]))
        diag = np.linalg.norm(m.extents)
        comps = []
        for c in nx.connected_components(g):
            sub = g.subgraph(c); simple = all(d == 2 for _, d in sub.degree())
            comps.append((len(c), simple, round(float(np.linalg.norm(np.ptp(uniq[list(c)], 0)) / diag), 2)))
        comps.sort(reverse=True)
        print(f"  {name}: faces {len(m.faces)}, open edges {int((cnt==1).sum())}, nonmanifold {int((cnt>2).sum())}, loops {len(comps)}: {comps[:6]}")

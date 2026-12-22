import sys, os, numpy as np
item = sys.argv[1]
sys.argv = ["x", f"assets/review/{item}/user_parts/regions.json", f"review/{item}"]
os.environ["RTP_OUT"] = "/shared/nas/data/m1/adadt2/nvrd/embodied/tools/out/trace"
import regions_to_parts as r
rw, pn = r.random_walker_weights, r.planar_necks
def rw2(topo, labels, n, colours=None):
    W = rw(topo, labels, n, colours)
    print("faces per label", np.bincount(labels, minlength=n), flush=True)
    print("RW winners", np.bincount(W.argmax(1), minlength=n), "max W per part", W.max(0).round(2), flush=True)
    return W
def pn2(topo, labels, n, colours, W):
    W2 = pn(topo, labels, n, colours, W)
    print("after planar winners", np.bincount(W2.argmax(1), minlength=n), flush=True)
    return W2
r.random_walker_weights, r.planar_necks = rw2, pn2
r.main()

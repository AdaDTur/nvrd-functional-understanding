import sys, os, numpy as np
item = sys.argv[1]
sys.argv = ["x", f"assets/review/{item}/user_parts/regions.json", f"review/{item}"]
os.environ["RTP_OUT"] = "/shared/nas/data/m1/adadt2/nvrd/embodied/tools/out/trace"
import regions_to_parts as r
def wrap(fn, name, lab_arg=1):
    def f(*a, **k):
        out = fn(*a, **k)
        topo = a[0]
        if isinstance(out, np.ndarray) and out.ndim == 1:
            sh = np.bincount(out, weights=topo.area_faces, minlength=8) / topo.area_faces.sum()
            print(f"after {name}: " + " ".join(f"{x:.3f}" for x in sh[:6]), flush=True)
        return out
    return f
for n in ("clean_labels", "crease_cut", "strip_appendages", "colour_patch_vote"):
    setattr(r, n, wrap(getattr(r, n), n))
r.main()

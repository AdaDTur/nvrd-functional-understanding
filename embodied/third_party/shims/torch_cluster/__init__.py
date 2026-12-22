"""Stand-in for torch_cluster.fps via the fpsample package (see ../README.md). Returns indices into src."""
import numpy as np
import torch
import fpsample


def fps(src, batch=None, ratio=0.5, random_start=True, batch_size=None, ptr=None):
    if batch is None:
        batch = torch.zeros(len(src), dtype=torch.long, device=src.device)
    ratio = float(ratio) if not torch.is_tensor(ratio) else float(ratio.item())
    out = []
    b = batch.cpu().numpy()
    pts = src.detach().cpu().numpy()
    for v in np.unique(b):
        idx = np.where(b == v)[0]
        k = max(1, int(np.ceil(len(idx) * ratio)))
        start = int(np.random.randint(len(idx))) if random_start else 0
        h = int(min(7, max(1, np.floor(np.log2(len(idx))))))
        sel = fpsample.bucket_fps_kdline_sampling(pts[idx], k, h=h, start_idx=start)
        out.append(idx[np.asarray(sel, dtype=np.int64)])
    return torch.as_tensor(np.concatenate(out), dtype=torch.long, device=src.device)

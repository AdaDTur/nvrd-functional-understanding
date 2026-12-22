"""Stand-in for torch_scatter.segment_csr via torch.segment_reduce (see ../README.md)."""
import torch


def segment_csr(src, indptr, out=None, reduce="sum"):
    r = {"add": "sum"}.get(reduce, reduce)
    lengths = (indptr[1:] - indptr[:-1]).to(torch.long)
    res = torch.segment_reduce(src.float(), r, lengths=lengths, axis=0, unsafe=True).to(src.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res

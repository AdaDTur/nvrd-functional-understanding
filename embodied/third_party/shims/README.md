Pure-torch stand-ins for the two compiled extensions Hunyuan3D-Part imports (2026-12-16). torch-scatter / torch-cluster
did not build against torch 2.14 here (the trimmed CUDA toolkit has no cusparse headers). Only the functions the code
calls are provided: torch_scatter.segment_csr (Sonata pooling) and torch_cluster.fps (X-Part point sampling).
Added to sys.path by embodied/part_decompose.py.

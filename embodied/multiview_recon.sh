#!/bin/bash
# Run from nvrd/ on ONE free GPU: CUDA_VISIBLE_DEVICES=<gpu> OPENROUTER_API_KEY=... PLAYWRIGHT_PY=... bash embodied/multiview_recon.sh <name> [views...]
set -e
C=/shared/nas/data/m1/adadt2/cache
export PYOPENGL_PLATFORM=egl HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache U2NET_HOME=$C/u2net
export LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib
N=$1; shift
venv_3d/bin/python -u embodied/multiview_recon.py generate $N "$@"
venv/bin/python -u embodied/multiview_recon.py judge $N
venv/bin/python -u embodied/multiview_recon.py pick $N
python3 embodied/sync_review_meshes.py

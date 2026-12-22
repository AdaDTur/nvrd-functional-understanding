#!/bin/bash
# Run from nvrd/ on ONE free GPU: CUDA_VISIBLE_DEVICES=<gpu> OPENROUTER_API_KEY=... PLAYWRIGHT_PY=... bash embodied/originals_canonical.sh
set -e
C=/shared/nas/data/m1/adadt2/cache
export PYOPENGL_PLATFORM=egl HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache U2NET_HOME=$C/u2net
export LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib
venv_3d/bin/python -u embodied/batch_originals_canonical.py --redo comb_hair__original__0
NAMES=$(ls embodied/assets/review | grep -E "__(original|canonical)__0$")
venv/bin/python embodied/mesh_qa.py $NAMES
python3 embodied/sync_review_meshes.py

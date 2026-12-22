#!/bin/bash
# 2026-12-21 (user: run it on one idle blender09 GPU): meshes for the newly selected shape-deformation and part-addition
# levels on blender09 GPU 2 only; then mesh QA on them and sync to the review site
cd /shared/nas/data/m1/adadt2/nvrd; set -a; . ./.env; set +a  # OPENROUTER_API_KEY (gitignored)
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2)
[ "$used" -lt 1000 ] || { echo "GPU2 busy ($used MiB)"; echo MESHESDONE; exit 1; }
C=/shared/nas/data/m1/adadt2/cache
export CUDA_VISIBLE_DEVICES=2 PYOPENGL_PLATFORM=egl HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache U2NET_HOME=$C/u2net LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib
venv_3d/bin/python -u embodied/batch_shapes.py --selected --mask_both && venv_3d/bin/python -u embodied/batch_textures.py --mask_both
NEW=$(ls -d embodied/assets/review/*__deform__* embodied/assets/review/*__add__* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')
echo "QA on: $NEW"
PLAYWRIGHT_PY=/shared/nas/data/m1/adadt2/nvrd/venv_pw/bin/python venv/bin/python embodied/mesh_qa.py $NEW
python3 embodied/sync_review_meshes.py
echo MESHESDONE

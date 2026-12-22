#!/bin/bash
# 2026-12-21: on the first free blender14 GPU (< 1 GB used), make the meshes of the newly selected shape-deformation and
# part-addition levels (adjudication round 3): Hunyuan3D-2 shapes + Hunyuan3D-Paint textures (existing meshes are
# skipped), mesh QA on the new ones, then sync to the review site. ONE GPU.
cd /shared/nas/data/m1/adadt2/nvrd; set -a; . ./.env; set +a  # OPENROUTER_API_KEY (gitignored)
while true; do
  G=$(ssh -o BatchMode=yes blender14.cs.illinois.edu "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits" 2>/dev/null | awk -F', ' '$2<1000{print $1; exit}')
  [ -n "$G" ] && break
  sleep 120
done
echo "$(date +%H:%M) GPU $G free on blender14"
C=/shared/nas/data/m1/adadt2/cache
ssh -o BatchMode=yes blender14.cs.illinois.edu "cd /shared/nas/data/m1/adadt2/nvrd && export CUDA_VISIBLE_DEVICES=$G PYOPENGL_PLATFORM=egl HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache U2NET_HOME=$C/u2net LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib && venv_3d/bin/python -u embodied/batch_shapes.py --selected --mask_both && venv_3d/bin/python -u embodied/batch_textures.py --mask_both"
NEW=$(ls -d embodied/assets/review/*__deform__* embodied/assets/review/*__add__* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')
echo "QA on: $NEW"
PLAYWRIGHT_PY=/shared/nas/data/m1/adadt2/nvrd/venv_pw/bin/python venv/bin/python embodied/mesh_qa.py $NEW
python3 embodied/sync_review_meshes.py
echo MESHESDONE

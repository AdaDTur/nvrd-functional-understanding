#!/bin/bash
# 2026-12-22: texture (shapes were made 2026-12-21) + judge + pick the 4 round-3 retries; was: retry the 4 round-3 meshes the QA judged "bad" with 3 other seeds, on the first free blender14 GPU (< 1 GB
# used; blender09's GPUs are in use by others); judge + pick here (the headless browser for the renders is local)
cd /shared/nas/data/m1/adadt2/nvrd; set -a; . ./.env; set +a  # OPENROUTER_API_KEY (gitignored)
NAMES="hammer_nail__deform__2 insert_screw__add__5 snip_stems__deform__5 water_plant__deform__1"
while true; do
  G=$(ssh -o BatchMode=yes blender14.cs.illinois.edu "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits" 2>/dev/null | awk -F', ' '$2<1000{print $1; exit}')
  [ -n "$G" ] && break
  sleep 120
done
echo "$(date +%H:%M) GPU $G free on blender14"
C=/shared/nas/data/m1/adadt2/cache
ssh -o BatchMode=yes blender14.cs.illinois.edu "cd /shared/nas/data/m1/adadt2/nvrd && export CUDA_VISIBLE_DEVICES=$G PYOPENGL_PLATFORM=egl HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache U2NET_HOME=$C/u2net LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib && venv_3d/bin/python -u embodied/retry_seeds.py texture $NAMES"
export PLAYWRIGHT_PY=/shared/nas/data/m1/adadt2/nvrd/venv_pw/bin/python
venv/bin/python -u embodied/retry_seeds.py judge $NAMES
venv/bin/python -u embodied/retry_seeds.py pick $NAMES
python3 embodied/sync_review_meshes.py
venv_3d/bin/python embodied/thor/import_review.py prepare $NAMES && venv_thor/bin/python embodied/thor/import_review.py convert $NAMES
echo RETRYDONE

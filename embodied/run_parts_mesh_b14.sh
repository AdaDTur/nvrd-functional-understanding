#!/bin/bash
# mesh the vision-model part images on ONE blender14 GPU (2026-12-16): ./run_parts_mesh_b14.sh <gpu> <asset>...
cd /shared/nas/data/m1/adadt2/nvrd
G=$1; shift
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
[ "$used" -lt 1000 ] || { echo "GPU$G busy ($used MiB)"; echo MESHDONE; exit 1; }
C=/shared/nas/data/m1/adadt2/cache
export CUDA_VISIBLE_DEVICES=$G PYOPENGL_PLATFORM=egl HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache U2NET_HOME=$C/u2net LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib
for a in "$@"; do venv_3d/bin/python -u embodied/parts_from_images.py mesh $a; done
echo MESHDONE

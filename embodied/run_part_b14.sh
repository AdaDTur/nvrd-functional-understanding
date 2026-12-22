#!/bin/bash
# part decomposition on ONE blender14 H100 (2026-12-16): ./run_part_b14.sh <gpu> <name> [extra flags]
cd /shared/nas/data/m1/adadt2/nvrd
G=$1; N=$2; shift 2
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
[ "$used" -lt 1000 ] || { echo "GPU$G busy ($used MiB)"; echo PARTDONE; exit 1; }
C=/shared/nas/data/m1/adadt2/cache
export P3SAM_BS=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib
venv_part/bin/python -u embodied/part_decompose.py $N --fp16 "$@" && venv_part/bin/python -u embodied/part_decompose.py $N --post
echo PARTDONE

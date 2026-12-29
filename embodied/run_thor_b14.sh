#!/bin/bash
# AI2-THOR runs on ONE blender14 GPU: run_thor_b14.sh <gpu> <script: agent|static> <episodes.json> [args]
# Refuses to start if another user's process is on that GPU.
cd /shared/nas/data/m1/adadt2/nvrd; set -a; . ./.env; set +a  # OPENROUTER_API_KEY (gitignored)
G=$1; S=$2; EP=$3; shift 3
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G)
others=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep "$uuid" | cut -d, -f1 | xargs -r ps -o user= -p | grep -v adadt2)
[ -z "$others" ] || { echo "GPU$G in use by: $others"; echo THORDONE; exit 1; }
C=/shared/nas/data/m1/adadt2/cache
export PATH=$C/vulkan/bin:$PATH LD_LIBRARY_PATH=$C/vulkan/lib VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json THOR_GPU=$G
# 2026-12-26: stop the run if another user's process appears on this GPU mid-run
( while sleep 60; do o=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep "$uuid" | cut -d, -f1 | xargs -r ps -o user= -p | grep -v adadt2)
  [ -z "$o" ] || { echo "another user ($o) started on GPU$G: stopping"; pkill -u adadt2 -f "embodied/thor/(static_select|agent).py"; exit; }; done ) &
GUARD=$!
M=${MODEL:-anthropic/claude-haiku-5.5}  # 2026-12-26: MODEL=<openrouter id> picks the model
if [ "$S" = static ]; then venv_thor/bin/python -u embodied/thor/static_select.py --model $M --episodes $EP "$@"
else venv_thor/bin/python -u embodied/thor/agent.py --model $M --episodes $EP "$@"; fi
kill $GUARD 2>/dev/null; echo THORDONE

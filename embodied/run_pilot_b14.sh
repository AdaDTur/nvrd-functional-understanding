#!/bin/bash
# AI2-THOR tool-selection run on ONE blender14 GPU (THOR renders with Vulkan): run_pilot_b14.sh <gpu> <episodes.json> [agent args]
cd /shared/nas/data/m1/adadt2/nvrd; set -a; . ./.env; set +a  # OPENROUTER_API_KEY (gitignored)
G=$1; EP=$2; shift 2
C=/shared/nas/data/m1/adadt2/cache
export PATH=$C/vulkan/bin:$PATH LD_LIBRARY_PATH=$C/vulkan/lib VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json THOR_GPU=$G
export LAYOUT_DEBUG=1 
venv_thor/bin/python -u embodied/thor/agent.py --model anthropic/claude-haiku-5.5 --episodes $EP "$@"
echo PILOTDONE

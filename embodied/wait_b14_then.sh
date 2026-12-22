#!/bin/bash
# wait for one free blender14 GPU (< 1 GB used), then run run_part_b14.sh there (2026-12-18)
# usage: wait_b14_then.sh <asset> [flags...]   (log: embodied/logs_part_<basename>.log)
cd /shared/nas/data/m1/adadt2/nvrd
A=$1; shift
while true; do
  G=$(ssh -o BatchMode=yes blender14.cs.illinois.edu "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits" 2>/dev/null | awk -F', ' '$2<1000{print $1; exit}')
  if [ -n "$G" ]; then
    echo "$(date +%H:%M) GPU $G free on blender14, starting $A"
    ssh -o BatchMode=yes blender14.cs.illinois.edu "bash /shared/nas/data/m1/adadt2/nvrd/embodied/run_part_b14.sh $G $A $*"
    exit
  fi
  sleep 120
done

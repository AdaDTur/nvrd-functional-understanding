#!/bin/bash
# wait for a blender14 GPU with no other user's process and < 1 GB used, then run run_thor_b14.sh there (2026-12-29)
# usage: MODEL=<openrouter id> nohup setsid embodied/wait_b14_thor.sh <log> <static|agent> <episodes.json> [args] &
cd /shared/nas/data/m1/adadt2/nvrd
LOG=$1; shift
while true; do
  G=$(ssh -o BatchMode=yes blender14.cs.illinois.edu '
    busy=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | while IFS=", " read p g; do
      [ "$(ps -o user= -p $p)" = adadt2 ] || echo $g; done)
    nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=", " read i u m; do
      [ "$m" -lt 1000 ] && ! echo "$busy" | grep -q $u && { echo $i; break; }; done' 2>/dev/null)
  if [ -n "$G" ]; then
    echo "$(date '+%m-%d %H:%M') GPU $G free, starting" >> "$LOG"
    ssh -o BatchMode=yes blender14.cs.illinois.edu "cd /shared/nas/data/m1/adadt2/nvrd && MODEL=$MODEL bash embodied/run_thor_b14.sh $G $*" >> "$LOG" 2>&1
    exit
  fi
  sleep 120
done

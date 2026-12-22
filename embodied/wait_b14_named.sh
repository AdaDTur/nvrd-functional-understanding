#!/bin/bash
# 2026-12-18: on the first free blender14 GPU, X-Part with the vision model's NAMED part boxes (no P3-SAM) for the comb
# and ladle originals, one after the other on that one GPU; then sync to the review site
cd /shared/nas/data/m1/adadt2/nvrd
while true; do
  G=$(ssh -o BatchMode=yes blender14.cs.illinois.edu "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits" 2>/dev/null | awk -F', ' '$2<1000{print $1; exit}')
  [ -n "$G" ] && break
  sleep 120
done
echo "$(date +%H:%M) GPU $G free on blender14"
for a in review/comb_hair__original__0 review/scoop_stir_soup__original__0; do
  echo "=== $a"
  ssh -o BatchMode=yes blender14.cs.illinois.edu "bash /shared/nas/data/m1/adadt2/nvrd/embodied/run_part_b14.sh $G $a --boxes /shared/nas/data/m1/adadt2/nvrd/embodied/assets/$a/vlm_parts/boxes.npy"
done
python3 embodied/sync_review_meshes.py
echo NAMEDDONE

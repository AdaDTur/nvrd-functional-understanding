#!/bin/bash
# 2026-12-12: regenerate the review meshes mesh_qa.py judged "bad" (mostly drop shadows turned into slabs) with the
# combined white-background + learned mask (image_to_3d.cut_out "both"), re-texture, re-check, sync to the site.
# Run from nvrd/ on ONE free GPU: CUDA_VISIBLE_DEVICES=<gpu> bash embodied/regen_bad_meshes.sh <backup_dir> <names...>
set -e
C=/shared/nas/data/m1/adadt2/cache
export PYOPENGL_PLATFORM=egl HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache U2NET_HOME=$C/u2net
export LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib
B=$1; shift
mkdir -p "$B"
for n in "$@"; do
  cp -r "embodied/assets/review/$n" "$B/"
  rm -f "embodied/assets/review/$n/raw.glb" "embodied/assets/review/$n/visual.glb" "embodied/assets/review/$n/visual_textured.glb"
done
venv_3d/bin/python -u embodied/batch_shapes.py --selected --mask_both
venv_3d/bin/python -u embodied/batch_textures.py --mask_both
venv/bin/python embodied/mesh_qa.py "$@"
python3 embodied/sync_review_meshes.py

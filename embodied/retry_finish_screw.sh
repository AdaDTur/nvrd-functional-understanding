#!/bin/bash
# finish the interrupted white-mask retry for insert_screw__canonical__0: texture seed 3, then judge, pick, sync
set -e
C=/shared/nas/data/m1/adadt2/cache
export PYOPENGL_PLATFORM=egl HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache U2NET_HOME=$C/u2net
export LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib RETRY_MASK=white
N=insert_screw__canonical__0
venv_3d/bin/python -u - <<PY
import os, sys
sys.path.insert(0, "embodied")
import trimesh
from PIL import Image
import image_to_3d as i3d, mesh_qa as mq
from hy3dgen.texgen import Hunyuan3DPaintPipeline
i3d.MASK_METHOD = "white"
d = "embodied/assets/review_seeds/$N/seed3"
if not os.path.isfile(os.path.join(d, "visual_textured.glb")):
    mesh = i3d.clean(trimesh.load(os.path.join(d, "raw.glb"), force="mesh"), max_faces=20000)
    rgba = i3d.cut_out(Image.open(mq.source_image("$N")).convert("RGB"))
    paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2"); paint.enable_model_cpu_offload()
    i3d.normalize(paint(mesh, image=rgba), 1.0).export(os.path.join(d, "visual_textured.glb"))
    print("texture seed 3 done", flush=True)
PY
venv/bin/python -u embodied/retry_seeds.py judge $N
venv/bin/python -u embodied/retry_seeds.py pick $N
python3 embodied/sync_review_meshes.py

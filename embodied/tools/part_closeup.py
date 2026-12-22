"""render one part of a split glb on its own, 4 views, for close comparisons: part_closeup.py <split.glb> <node> <out.png>"""
import sys, os, io
sys.path.insert(0, "/shared/nas/data/m1/adadt2/nvrd/embodied")
import trimesh, mesh_qa as mq
from PIL import Image
sc = trimesh.load(sys.argv[1]); node = sys.argv[2]
g = [sc.geometry[n] for n in sc.geometry if n.startswith(node)]
m = g[0] if len(g) == 1 else trimesh.util.concatenate(g)
tmp = os.path.splitext(sys.argv[3])[0] + "_part.glb"; m.export(tmp)
v = mq.render_all(["p"], {"p": os.path.abspath(tmp)})["p"]
ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in v]
o = Image.new("RGB", (512 * 4, 512), "white")
for i, im in enumerate(ims): o.paste(im, (512 * i, 0))
o.resize((1024, 256)).save(sys.argv[3])

"""Headless AI2-THOR check: start CloudRendering on one GPU, load a kitchen, save the agent's view."""
import os, time
from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering
from PIL import Image

t0 = time.time()
c = Controller(platform=CloudRendering, scene="FloorPlan1", width=640, height=480, fieldOfView=90,
               gpu_device=0, server_timeout=300)
ev = c.step("RotateRight")
out = os.path.join(os.path.dirname(__file__), "smoke_view.png")
Image.fromarray(ev.frame).save(out)
print("ok", c.build_url if hasattr(c, "build_url") else "", "success:", ev.metadata["lastActionSuccess"],
      "objects:", len(ev.metadata["objects"]), f"{time.time()-t0:.0f}s ->", out)
c.stop()

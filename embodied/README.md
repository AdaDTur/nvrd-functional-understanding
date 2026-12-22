# Embodied tool selection: novel objects in AI2-THOR

Pilot pipeline that turns a generated novel-object image into a 3D asset an AI2-THOR agent can find,
pick up and inspect. Selection only: success is choosing the right object, not physically using it.
Objects so far: `pump_air` (the affordance-only "pump" image, now in the affordance-guided set) and `comb_hair`.

## Pipeline

| step | script | env | output (`assets/<id>/`) |
|---|---|---|---|
| 1–4, 6. image → textured mesh, cleanup, scale, collision hulls, turntable + views | `image_to_3d.py <image> <id> --size_m <m> [--texture]` | `venv_3d` | `raw.glb`, `visual.glb`, `collision/`, `turntable.mp4`, `views.png`, `asset.json` |
| Inspect, clean views | `inspect_views.py <id>` | `venv_3d` | `inspect_sheet.png` (+ `inspect_poses.json`, the canonical 10 poses) |
| 5. mesh → AI2-THOR runtime asset | `thor/glb_to_thor.py <id> --mass_kg <kg>` | `venv_thor` | `thor/<id>.json`, `albedo.png`, `normal.png` |
| Inspect, in simulator | `thor/inspect_in_thor.py <id> [--house N]` | `venv_thor` | `thor/scene_view.png`, `held_view.png`, `inspect_sheet_thor.png`, `log.json` |

The 3D viewer page (`viewer/index.html`) is published as the "Pump 3D Check" artifact.

## Environment (everything lives on the NAS, not in `$HOME`)

```bash
C=/shared/nas/data/m1/adadt2/cache
# 3D generation (Hunyuan3D-2 shape + Paint); run from nvrd/
export HF_HOME=/shared/nas/data/m1/adadt2/huggingface_cache U2NET_HOME=$C/u2net PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH=$C/cuda-12.6/targets/x86_64-linux/lib   # only needed for --texture
# AI2-THOR (headless CloudRendering via Vulkan)
export PATH=$C/vulkan/bin:$PATH LD_LIBRARY_PATH=$C/vulkan/lib VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
```

`~/.ai2thor` and `~/.prior` are symlinks into `$C` (those libraries hardcode their cache paths).
CUDA 12.6 `nvcc` (for building Hunyuan3D-Paint's extensions) is at `$C/cuda-12.6`, installed with
micromamba (`$C/bin/micromamba`, `MAMBA_ROOT_PREFIX=$C/mamba`).

## Things that are not obvious

- **venv_3d pins** `transformers==4.57.1` and `diffusers==0.35.2`: transformers 5.x renamed DINOv2's
  weights, so Hunyuan3D-2's image encoder fails to load.
- **Mesh cleanup uses trimesh**, not Hunyuan3D's pymeshlab postprocessors: pymeshlab's file I/O needs
  `libOpenGL.so.0`, which this machine lacks.
- **AI2-THOR build**: the default 5.0 build has no `CreateRuntimeAsset`; use objathor's pinned
  `THOR_COMMIT_ID`, and only in the `Procedural` (ProcTHOR) scene, not FloorPlans.
- **Axes**: glTF is right-handed, Unity left-handed. The converter mirrors x and reverses triangle
  winding; trimesh already flips UV v on load, so UVs pass through unchanged.
- **Asset origin** is the bounding-box centre, because THOR rotates a held object about its origin.
- **Inspect mapping**: the same view as `inspect_views.py` pose (yaw, pitch) is
  `RotateHeldObject(rotation={x: pitch, y: 180 - yaw, z: 0})`.
- **RotateHeldObject is refused** after `MoveHeldObject`, or right after `LookAtObjectCenter`, so
  frames are cropped around the object instead of moving it closer.
- **Instance segmentation doesn't include runtime assets**, so the object's screen box comes from
  projecting its world bounding box through the camera (`project_bbox`).
- **Start pose**: of the reachable poses where THOR reports the object `visible`, the one where it
  looks largest on screen.

# Handoff guide: novel-tool affordance project (state as of 2026-12-22)

This guide is for a new Claude instance picking up this project. It was written at the end of a long working session
run through Grok Build, when the user moved to Claude Code in VSCode on the **same server**: every file named here is
still on disk. Read [CLAUDE.md](CLAUDE.md) first for the standing rules; this file is the full context.

Contents:
1. People, machines, repos, environments
2. The three threads of work, and where each stands
3. Thread C in detail: novel tools -> perturbations -> adjudication -> 3D -> part splits -> AI2-THOR
4. Where we are picking up from (open tasks)
5. Things tried that FAILED or were rejected: do not retry
6. Unknowns and open decisions
7. Operational recipes (sheet pull, part splits, THOR runs, rendering, pushing)
8. Gotchas

---

## 1. People, machines, repos, environments

### The user
- PhD student. GitHub `AdaDTur`. Rater ID on the study pages: **AD**. Other raters: AT, HH (also "ember"), JK. On the
  public site, show them only as "Rater 1-3".
- Pronouns not stated: use **they/them**.
- Works iteratively: short messages ("Any update?", "Regen", "Pushed, check the ratings"), reviews outputs visually on the
  study site, and makes the call on every design choice. Propose, don't decide.
- Strong preferences, all from explicit requests:
  - **No cost/credit reports.** Only say something when a limit blocks the work (out of credit, key cap).
  - **Delete rejected attempts.** "Don't keep the other attempts, delete them all. Only keep the one I told you to keep."
    No `_v2` scripts or folders left beside the originals.
  - New generations **overwrite in place**. A novel object goes to `affordance-test/data/<id>/<id>.png`, a perturbation
    to `data/<id>/<pert>/<k>.png`. No scratch or separate folders.
  - Prefer **simple, open prompts** that give the image model freedom. They repeatedly rejected over-constrained prompts.
  - **GPU rule** (below) is strict.
  - Historically the user pushed git themselves and Claude gave the commands. On 2026-12-22 they asked Claude to push
    everything. Ask before pushing again unless told.
  - Don't send test rows to the study sheet. In browser tests, intercept `script.google.com` and abort the request.

### Machines (University of Illinois CS lab)
- **blender09.cs.illinois.edu**: 4x V100. The Claude session runs here, so `hostname` reports blender09. Other people
  use these GPUs. Avoid them unless the user OKs a specific idle GPU.
- **blender14.cs.illinois.edu**: 8x H100. Reach it with `ssh -o BatchMode=yes blender14.cs.illinois.edu '<cmd>'`. The
  NAS is shared, so the same paths work. This is where AI2-THOR and most GPU jobs ran (GPU 5 lately). Most of its GPUs
  are often full of other users' jobs (xuejunz2, heng6, ...).
- **GPU rule** (the user's words: "Unless I specify, let's always assume we CANNOT use the GPUs if someone else's runs
  start, keep it up."):
  - Before launching, check the owners of every process on the GPU, not just its memory use:
    `nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader` then `ps -o user= -p <pid>`.
  - Use one GPU at a time.
  - If another user's job appears on our GPU mid-run, stop our run and move off.
  - If nothing is free, queue behind a watcher that waits for a free GPU.
  - Our own two processes on one GPU (e.g. THOR plus Hunyuan) are fine.
  - `embodied/run_thor_b14.sh` refuses to start on a GPU that another user is on. Long runs were wrapped in a watchdog
    loop that kills our run when another user appears.
- Shared cache: `/shared/nas/data/m1/adadt2/cache`. It holds `vulkan/` (Vulkan loader for THOR), `cuda-12.6` (headers
  added via micromamba for building `custom_rasterizer`) and the HF caches.
- Not installed: `node`, `gh`, `openpyxl` in the system python.

### Repos (all under `/shared/nas/data/m1/adadt2/`)
| Folder | Remote | Branch | What |
|---|---|---|---|
| `nvrd/` | github.com/AdaDTur/nvrd-functional-understanding | master | All code and data. `README.md` is the original NVRD paper (EMNLP "Would you still call this Dax?"); `affordance-test/` = the affordance projects; `embodied/` = 3D + AI2-THOR |
| `prolific-novel-concepts/` | github.com/AdaDTur/prolific-novel-concepts | main | GitHub Pages site with all study and review pages: https://adadtur.github.io/prolific-novel-concepts/ |
| `cs598-final-report/` | github.com/AdaDTur/cs598-final-report | main | LaTeX class report (CS598) on the ORIGINAL NVRD novel objects' affordances. Synced with Overleaf through git |
| `Aff-Grasp/` | third-party | | Not used recently |

To clone elsewhere: the three AdaDTur repos. Large files are **not** in git (see `.gitignore`): meshes, renders, venvs,
Hunyuan clones and run screenshots stay on the NAS. A fresh clone elsewhere would need the meshes regenerated or
copied.

### Python environments (in `nvrd/`, not in git)
| venv | Used for |
|---|---|
| `venv` | default: image generation, sheet pulls, plotting, mesh sync (python 3.10) |
| `venv_3d` | Hunyuan3D-2 shape + Paint (`image_to_3d.py`, `batch_*`, `retry_seeds.py`, `retexture.py`), import prepare. `custom_rasterizer` rebuilt for sm_70 **and** sm_90 (backup of the sm_70 build: `embodied/patches/backups/`) |
| `venv_part` | Hunyuan3D-Part (P3-SAM/X-Part) and the CPU part-split pipeline `regions_to_parts.py` (pymeshlab, scipy, skimage) |
| `venv_thor` | AI2-THOR (pinned commit `b92f8068…`, CloudRendering). `ai2thor/controller.py` is patched, see `embodied/patches/` |
| `venv_pw` | Playwright + headless Chromium, for rendering pages and meshes (`PLAYWRIGHT_PY=.../venv_pw/bin/python`) |
| `venv_vlm` / `venv_phi` / `venv_vlm5` / `venv_sam3` | open VLM labeling (Molmo2; Phi-3.5 needs transformers 4.46; Gemma-4/Qwen3.5 need transformers 5.x); SAM3 |

### Keys and services
- OpenRouter key: `nvrd/.env` (`OPENROUTER_API_KEY=...`, gitignored, mode 600). Run scripts `source` it. Never commit
  keys. The user tops up credit themselves.
- Image model: the **newest gpt-image** on OpenRouter, currently `openai/gpt-image-2.6-sunburst`. Check
  `GET https://openrouter.ai/api/v1/images/models` before big runs. Judge model: `gpt-6-astra`. THOR agent model so far:
  `anthropic/claude-haiku-5.5` via OpenRouter.
- Study responses all go to ONE Google Sheet, "Affordance Study Responses" (Drive id
  `1g7XVCaHjreTH8XWP50LDQEhi6AFQnwuH0ucNKakHe0w`), through an Apps Script web app:
  `https://script.google.com/macros/s/AKfycbywIgg7tMNJVidcxyG25I9tU15H0CYPm_BQvs_DGCQIvBmGtjBsiIClNdRVg9ZNy9W5Rw/exec`.
  - Pages POST `{participant, group, results}`. Groups seen: affordance study, validation, `perturbation` review,
    adjudication, `part-regions`, `part-mesh-review`, `part-paint`.
  - To read the sheet: download it as xlsx with the claude.ai Google Drive connector
    (`download_file_content`, exportMimeType xlsx). Without the connector, ask the user to export it.
  - Parse `xl/sharedStrings.xml` directly (no openpyxl); each JSON blob is one shared string.

### Memory
Claude's auto-memory for this project is `~/.claude/projects/-shared-nas-data-m1-adadt2-nvrd/memory/` (index:
`MEMORY.md`). Same server and same project folder, so it carries over. It holds: the VLM roster, the human pilot data
location, the image model, save-to-data, no cost reports, the novel-objects goal, the rejected SYNTHIA composition and
the GPU rule.

---

## 2. The three threads of work

### Thread A: CS598 class report (original NVRD novel objects). Status: written; last commit 2026-12-09
- Repo `cs598-final-report/`. Topic: functional understanding (affordances) of the **original NVRD novel objects**
  (30 objects, `shape_*`): VLM part-level functionality labels vs humans.
- Two phases:
  - **Phase 1, agreement**: people and models pick functionalities per part from a bank.
  - **Phase 2, validation**: people rate a model's answer as Agree / Neutral / Disagree.
- The user asked to keep the new affordance-guided objects **out** of this report.
- Figures: model short names (Gemini, Llama, Mistral, GLM, Claude ...). Gemini-3.8 Flash is marked "(adv)", meaning
  advantaged.
- Probably finished. If asked, pull first: the user also edits in Overleaf.

### Thread B: human and model affordance studies on the original novel objects (feeds Thread A). Status: done
- Code: `affordance-test/code/{model_probing,study_assets,plotting}`. Results: `affordance-test/json/`. Responses:
  `affordance-test/responses*.csv`.
- Human pilot: `nvrd/affordance-study-results/pilot/` (see memory).
- Study pages: `prolific-novel-concepts/affordance-study/` and `affordance-validation/`.
- Model roster (memory `vlm-study-roster-4b`):
  - ~4B open models: Molmo2-4B, Phi-3.5-vision, Gemma-4 E4B, Qwen3.5-4B, plus GPT-5.4 via OpenRouter (enum-constrained,
    no logprobs).
  - "Batch 2" models acting as participants (`model_participant_*.json`): Gemini-3.8 Flash, Claude Sonnet 5.5, GLM-5V,
    Grok-4.7, Llama-4 Maverick, Mistral Medium 3.5.
  - Validation study models: Molmo, Qwen, Gemma (Molmo later swapped for a batch-2 model).
- Main finding: human-human agreement was low. The report explains it.

### Thread C: affordance-guided novel tools -> embodied tool selection. **Active**
Section 3 covers it in full. The arc:
1. Generate "somewhat novel versions of existing tools" for 11 everyday tasks.
2. Perturb them at 5 levels (shape deformation, part addition, part removal).
3. Humans adjudicate the last recognisable level.
4. Build 3D meshes of the selected versions plus the originals and the canonical (standard) tools.
5. Split them into parts from the user's hand-drawn regions.
6. Import into AI2-THOR, where a VLM agent must pick the right tool for a task among distractors.

---

## 3. Thread C in detail

### 3.1 Objects (11), `affordance-test/data/<id>/`
| id | task phrase (SCENARIOS) | canonical tool |
|---|---|---|
| comb_hair | detangling and combing hair | comb |
| cut_food | cutting food | knife |
| dig_soil | digging a small hole in garden soil | trowel |
| hammer_nail | hammering a nail into a wooden board | hammer |
| insert_screw | driving a screw into a piece of wood | screwdriver |
| peel_vegetable | peeling the skin off a potato | peeler |
| roll_dough | rolling out dough flat | rolling pin |
| scoop_stir_soup | scooping and stirring soup | ladle (the user's own purple-coral ladle is the reference "essence") |
| snip_stems | snipping the stems of cut flowers | floral snips |
| squeeze_juice | squeezing juice out of a citrus fruit | citrus juicer |
| water_plant | watering a plant | watering can |

`SCENARIOS` in `code/image_generation/generate_affordance_guided.py` has 30 tasks in total; the others are distractor
options in recognition tests.

Layout:
- `data/<id>/<id>.png` is the novel object ("original", level 0).
- `data/<id>/canonical/canonical.png` is the standard tool (`generate_canonical.py`).
- `data/<id>/{deform,add,remove}/1..5.png` are the perturbations. `texture/` exists for some objects but texture shift
  was dropped from the studies as uninteresting; `style` was dropped too.

**Goal (from the user):** "somewhat novel unique versions of existing tools", then perturb them further. Not maximal
novelty. Novelty should come from funky colours, textures and shapes while the tool still visibly works.

### 3.2 Generation pipeline (done; regenerate only on request)
`generate_affordance_guided.py` works as follows:
- The image model generates the object.
- The judge (`gpt-6-astra`) checks visual novelty and practicality and can edit the prompt between retries.
- A recognition test follows: 3 models must label the object from a shuffled pool of 5 task options (4 random + the
  correct one). The object is kept if at least 2 of the 3 get it right.
- `quick_generate.py` is a minimal manual script the user can edit and run.

### 3.3 Perturbations, `perturb_objects.py` (final protocols)
- **Shape deformation**:
  - Prompt `SHAPE_PROMPT_KINDS`: "Deform the shape of this object in a new way. Shape deformation can mean moulding,
    sculpting, stretching, squashing, bending, denting or twisting it, not just twisting it or adding ornamental curls
    and holes."
  - Chained: level k edits level k-1.
  - `SHAPE_CANDIDATES=2` per level; keep the gentler one, i.e. the higher silhouette IoU against the previous level,
    with judge-approved candidates first.
- **Part addition**: a simple open prompt, "Add a new functional part to this <tool>." Per-object overrides in
  `ADD_PROMPT_SIMPLE_FOR`:
  - roll_dough: "...to this rolling pin. No text." (otherwise it became a lint roller)
  - hammer_nail: "...to this workshop tool. No text." (it drew text labels)
  - Chained. The added part only has to not ruin the function.
- **Part removal**: the judge plans 5 chunks so that about 20/40/60/75/90% of the object is gone by level 5.
- `judge_trajectories.py`: a whole-sequence judge checking valid, monotonic and progressive.
- Options go BEFORE the object id on the command line. `--from 5` placed after the id was silently ignored and
  overwrote a sequence.

### 3.4 Review, recognition, adjudication (site: `prolific-novel-concepts/perturbation-study/`)
- `review.html`: one page with a View selector:
  - Images view: perturbation review, with Good/Regenerate verdicts in `json/perturbation_review_verdicts.json`.
  - Mesh view: 3D meshes plus the **part viewer** (`parts.js`).
  - User link: `https://adadtur.github.io/prolific-novel-concepts/perturbation-study/review.html?ID=AD`.
- `perturbation_recognition.py`: per accepted sequence, models (Claude Sonnet 5.5 replaced Llama) pick the task from
  all 30. Records the last recognised level. Output: `json/perturbation_model_recognition.json`. Use `--redo` to
  re-score sequences.
- `occlusion_maps.py`: "keep"-window occlusion maps, shown on the review page.
- `adjudicate.html`: raters pick the last recognisable level per sequence.
  - Round 3 (`deform_and_add_1218`) covered deform + add. Plurality vote, median rounded down on ties, the 3 named
    raters only (the no-ID submission excluded).
  - Results: `perturbation-study/adjudication_results.json`. The local copy with rater IDs is
    `json/perturbation_adjudication_round3.json`.
- **Final adjudicated levels** (0 = the original itself; that version is skipped):

| object | deform | add | remove |
|---|---|---|---|
| comb_hair | 2 | 5 | 3 |
| cut_food | 5 | 5 | 3 |
| dig_soil | 5 | 5 | 2 |
| hammer_nail | 2 | 5 | 2 |
| insert_screw | 4 | 5 | 2 |
| peel_vegetable | 5 | 5 | 2 |
| roll_dough | 0 | 2 | 1 |
| scoop_stir_soup | 1 | 4 | 1 |
| snip_stems | 5 | 5 | 2 |
| squeeze_juice | 2 | 5 | 5 |
| water_plant | 1 | 5 | 1 |

### 3.5 3D meshes (`embodied/`, Hunyuan3D-2), 54 meshes, all done
- Names: `<id>__original__0`, `<id>__canonical__0`, `<id>__<pert>__<k>` (adjudicated levels).
  Folder: `embodied/assets/review/<name>/` with `raw.glb`, `visual.glb` and `visual_textured.glb`.
- Shape plus Hunyuan3D-Paint texture, with `--mask_both` (white + learned background mask; removes drop-shadow slabs).
  Use `RETRY_MASK=white` for thin parts the learned mask drops: the canonical screwdriver's shaft vanished under "both".
- `mesh_qa.py`: `gpt-6-astra` judges renders as ok/minor/bad, saved to `assets/review/mesh_qa.json`. `retry_seeds.py`
  generates other seeds, textures them, judges them and picks the best. `retexture.py` fixes wrong colours (canonical
  hammer, rolling pin).
- `sync_review_meshes.py` copies meshes and part splits to the site and writes `meshes/parts.json` with `updated`
  stamps.
- Known weak mesh: `peel_vegetable__deform__5` has a rounded, slotted blade instead of a sharp one.
  - 4+ seeds and a multi-view attempt didn't fix it.
  - A procedural flat blade was rejected as "terrible".
  - The user accepted the current mesh.

### 3.6 Part splits from hand-drawn regions (the user's main manual task right now)
Flow:
1. The user draws rough polygons per part on `regions.html` (items in `regions_items.json`: 54 images; 28 annotated
   so far). Save sends them to the sheet (group `part-regions`).
2. `embodied/pull_regions.py <sheet.xlsx> [--all]` keeps the newest save per item and writes
   `assets/review/<item>/user_parts/regions.json`. It then runs `regions_to_parts.py` (venv_part, CPU, about 30 s per
   item, 4 in parallel), syncs to the site, and writes:
   - `regions_saved.json`, `part_verdicts.json` and `part_paint_saved.json` to the site
   - `assets/review/part_mesh_verdicts.json` locally
   - a printout of the NEEDS FIX items with notes
3. The user reviews splits in the part viewer (review page, Mesh view, "Part-level meshes", **Split** version) and marks
   **Good / Needs fix + note** (group `part-mesh-review`).
   - A Needs fix on an older mesh version shows as cleared once the mesh is regenerated (`mesh_updated` <
     `parts.json` `updated`).
   - `assets/review/part_mesh_flags.json` holds Claude's own flags (currently: `comb_hair__canonical__0|split`, end
     tines).
4. **3D paint brush** (new 2026-12-22, on the Split version):
   - Paint mode, "as <part>", brush size, undo, clear, Save (group `part-paint`).
   - Strokes are points in the mesh's own coordinates plus a radius.
   - `pull_regions.py` writes them to `user_parts/paint.json`. `regions_to_parts.apply_paint` fixes the faces within
     the radius to the painted part; painted vertices become random-walker seeds.
   - Tested headless, but the user has **not used it yet**.

`regions_to_parts.py` pipeline, in order:
1. **2D labels.** The polygons become a 256×256 label grid: clipped to the photo's silhouette, the smallest region wins
   overlaps, gaps are filled by BFS.
2. **Camera fit.** Orthographic grid search on silhouette IoU, a colour tie-break, then chamfer refinement
   (`parts_from_images.fit_view`).
3. **Outline warp** (demons registration of the photo outline onto the mesh projection).
   - Used only if the rigid fit IoU < `WARP_MAX_IOU=0.82` and the warp gains at least 0.01.
   - Skipped if any part would lose >75% of its visible faces. It deleted the knife's thin bolster on a well-fitted
     mesh.
4. **Face labelling.**
   - Visible faces take the label under them; faces landing on background take the nearest labelled pixel.
   - Hidden faces copy the nearest visible face.
   - Then `clean_labels`.
5. **`crease_cut`.** Band min-cut along concave creases, plus a colour term: `COLOUR_WEIGHT=8`, used when two parts'
   median Lab colours differ by more than `COLOUR_MIN_SEP=8`. Region-prior weight is 0 (off).
6. **`strip_appendages`.** Thin pieces, measured by shape diameter on a 3k-face proxy, move to a part they touch; or,
   if they touch none, to a nearby part of similar thickness (`SIMILAR_THICK=0.35`, `SIMILAR_GAP=0.06`). The second
   rule is the comb tine → teeth fix.
7. **Paint**, if `paint.json` exists.
8. **`smooth_split`.**
   - Random-walker weights: `RW_SEED_RINGS=8`, `RW_BETA=0`, `RW_COLOUR=3`. Diffusion is slowed across colour edges
     between differently coloured parts, using only parts within 8 rings.
   - `planar_necks`: two same-colour parts meeting around a neck get a flat plane cut (`NECK_FLAT=0.5`), unless the
     plane would swallow more than 40% of a part.
   - Triangles are clipped at equal weight.
9. **`cap_openings`.** Every opening the cut made is closed; holes the source mesh already had are left. Surface shares
   are computed before capping.

Outputs go to `user_parts/`: `split.glb`, `parts.json`, `labels_2d.png`, `boxes.npy`, `parts_names.json`.

For testing without overwriting real outputs:
- `RTP_OUT=<dir>`: write outputs elsewhere.
- `RTP_PAINT=<file>`: use test paint.
- `RTP_WARP_MIN_GAIN` and `RTP_COLOUR_WEIGHT`: override the constants.
- Note: re-running a Good item with a changed pipeline can change it. Only reprocess flagged items unless told.

**Current split verdicts (2026-12-22): 22 Good, 6 Needs fix.**

Needs fix:
- `comb_hair__add__5`: parts (hair pick base, massager) spill outside the drawn regions.
- `comb_hair__canonical__0`: end tines go with the spine (Claude's flag; "needs 3D painting").
- `comb_hair__original__0`: the left-most tine is attached to the handle.
- `cut_food__add__5`: the grater is partly attached to the handle.
- `dig_soil__add__5`: the sifting compartment is connected to the blade.
- `peel_vegetable__deform__5`: the user asked to bring back the old blade. **Done**: restored, and the flat-blade code
  was deleted. Awaiting re-rating.

The plan for the other 5 is for the user to fix them with the paint brush; then pull and process.

Good:
- comb deform2 and remove3
- cut_food canonical, original, deform5 and remove3
- dig_soil canonical, original, deform5 and remove2
- hammer_nail: all of canonical, original, add5, deform2 and remove2
- insert_screw canonical, original, deform4 and remove2
- peel_vegetable canonical and original
- scoop_stir_soup original

26 of 54 items have no regions yet: the user still has to annotate them.

### 3.7 AI2-THOR (`embodied/thor/`)
- All 54 meshes are imported. `thor/import_review.py`:
  - `prepare` (venv_3d) scales each mesh to its real size (`SIZES`) and builds CoACD collision hulls.
  - `convert` (venv_thor) runs `glb_to_thor.py`. The output is `embodied/assets/<name>/thor/<name>.json`.
- `env.py ToolSelectionEnv`:
  - Builds a ProcTHOR house, then places the candidates on the largest surface; if they don't fit, it tries the next 2
    surfaces, then the next house.
  - Candidates get neutral ids `object_A...`.
  - Actions: move/turn/look, pick_up(x,y), put_down(x,y), inspect (10 fixed poses as one contact sheet), done.
  - `scene_view()` is for static mode: the best viewpoint with outlined, lettered objects, plus a close-up per object.
  - `inspect_all()` builds the 10-view sheet of every candidate.
  - Forced-inspect episodes refuse `done` until every object has been inspected.
- `agent.py`: embodied runs; `--max_steps 60`, doubled for inspect episodes.
- `static_select.py`: one scene image plus close-ups (plus inspection sheets if `inspect`), then `ANSWER: <letter>` or
  `NONE`. Episodes sharing a layout are rendered once.
- Run on blender14: `embodied/run_thor_b14.sh <gpu> <agent|static> <episodes.json> [--only ids]`. It sources `.env`,
  sets Vulkan and refuses a GPU another user is on. Outputs go to `embodied/runs/<model>/<episodes stem>[__static]/`.
- **Results so far** (model: Claude Haiku 5.5):
  - v1, knife + trowel, 90 episodes (5 target versions × 3 distractor types × 3 seeds; 4 distractors):
    - Static: **64/90**. By target version: canonical 18/18, novel 14/18, add 13/18, remove 12/18, deform 7/18.
    - Embodied, start 0.8–1.8 m, 40 steps: 14/30 (seed 1).
    - Embodied, start 0.5–1.0 m, 60 steps: **9/30**, worse. Knife episodes often picked the trowel; 6 times it said
      done holding nothing.
  - **v2 factorial (static, seed 1, 476 episodes)**: `episodes/build_selection_v2.py`, analysis
    `thor/analyze_v2.py`.
    - Targets: the 19 items whose split was Good at build time. Distractors: any imported mesh.
    - Factors:
      - number of distractors: 0, 2, 4
      - distractor type: familiar = other tasks' canonical tools; novel = other tasks' originals, never versions of
        the same object; mixed
      - the target task's canonical present or absent
      - forced inspection on or off
    - "None of these" is allowed and scored separately.
    - Overall: target 41%, canonical 40%, distractor 8%, none 11%.
    - With the canonical present, it picks the canonical 90% of the time (target 8%).
    - With the canonical absent: target 59%, none 23%, distractor 18%.
    - Deform targets are hardest. With 0 distractors, "none" is 42% without inspection and 32% with it; it falls with
      more distractors.
    - Inspection helps slightly (+5 points of target picks when the canonical is absent).
    - Distractor type barely matters.

---

## 4. Where we are picking up from (open tasks, in rough priority)
1. **Paint fixes.** When the user says they painted, download the sheet and run `python3 embodied/pull_regions.py
   <xlsx>`. It reprocesses items with new paint. Render, check, then give a push command, or push if allowed.
2. **More region annotations**: 26 items are left; the user draws them. Process them the same way when told.
3. **Rebuild v2 episodes** after more splits turn Good. `build_selection_v2.py` reads the current Good list. Hammer
   original and add5 became Good after v2 was built, and comb, knife and others are missing novel targets.
4. **Proposed and not yet approved**:
   - static v2 seeds 2–3 (`--seeds 3`, about 3 h each on one H100)
   - the embodied version on a subset (canonical absent; 0 and 4 distractors; inspect on and off)
   Ask the user.
5. Possibly: the THOR asset of `peel_vegetable__deform__5` (round blade) if it is ever used as a target.
6. Thread A/B only if asked (the report is done).

---

## 5. Tried and FAILED or rejected: do not retry without being asked

### Novel-object generation
- **Two judges** (novelty + function/practicality) jointly editing the prompt: dropped. The user does manual curation
  instead.
- **"Prioritise the primary/working part, change the rest"**: removed at the user's request. Don't reintroduce it.
- The prompt word **"organic"**, and prompts asking for **holes**: rejected. The dig_soil object had a big hole, which
  is impractical.
- Feeding **explicit NVRD colour/material/texture banks**: produced minimalist "Hilton hotel decor" objects.
- **The ladle as an in-context example**: every object came out with the same colour scheme.
- **Judge with 4 prompt-editing retries** on the hammer: scrapped. Models also drift to **holographic sparkly colours**;
  push for diversity.
- **SYNTHIA-style affordance composition** (2026-12-09): rejected. Keep single tools in novel forms. SYNTHIA is still
  used for its vocabulary.
- **Saving attempts into separate or scratch folders**: forbidden.

### Perturbations
- **Part addition:**
  - "loopy loops"
  - weird spikes
  - functionality lost
  - judge "improvements" that made edits too minimal
  - Final answer: the simple open prompt.
- **Shape deformation:**
  - Early versions only twisted the object and added ornamental curls.
  - Rejected variants, all deleted:
    - a list-of-operations prompt
    - one operation per level
    - showing history or earlier levels
    - "large change" wording
    - "moderate/clear" intensity sentences (too mild)
    - reference images
  - Final: the KINDS prompt plus 2 candidates with the gentler one kept.
- **Part removal:** at first it removed almost nothing by level 5. Final: the planned-chunk approach.
- Texture shift and style: dropped from the studies.
- Occlusion "hide" method: almost no signal. Replaced by "keep" windows.

### 3D meshes
- The single-view Hunyuan3D-2 peeler (deform 5) blade can't be fixed by seeds, multi-view (Hunyuan3D-2mv) or a
  procedural flat blade (user: "looks terrible").
- `mask both` drops thin parts: use `RETRY_MASK=white` for those.

### Part decomposition
- **P3-SAM / X-Part automatic parts**: split the comb's teeth across many parts. The user wants teeth/tines as ONE part.
- **VLM-named parts + X-Part boxes**: mediocre.
- **"Reassembly"**: generating each part as a separate image, meshing it and reassembling looked terrible.
- Inside `regions_to_parts.py`, these were tried and removed:
  - A region-prior vote (`REGION_WEIGHT` 8 or 4): ragged edges, and it didn't fix the comb tines.
  - Moving thin patches that touch no part using a "protrusion" heuristic: it put the knife handle's hole rim on the
    blade.
  - `RW_BETA>0` (crease pull in the smoothing): zigzag edges at tine roots.
  - Capping only openings below 0.35 of the part's size: left parts hollow.
  - The **colour-patch vote** (whole same-colour patches go to the outline's majority part):
    - It reinforced projection errors on the knife (add 5).
    - It pulled the green sifting compartment onto the blade.
    - It changed a Good screwdriver.
  - A face-label fallback for strip-like parts: shards.
  - Adaptive random-walker seed depth: no effect.
  - The outline warp on well-fitted meshes: deleted thin parts. Now gated.

### AI2-THOR
- Local viewing on Linux: impossible. The build that imports our objects is macOS-only (`thor/view_local.py`).
- Start distance 0.8–1.8 m: tools were a few pixels wide. The closer start did not improve the embodied score
  (9/30 vs 14/30).
- Five objects plus kitchen items didn't fit on one counter: `keep_items: []`.
- Static mode's first close-ups (crops of the overview) were tiny and caught neighbours: now per-object close-ups from
  the nearest spot.

### Affordance labeling (Thread B)
- GPT-5.4 with reasoning: not comparable to the open models. That run was removed; reasoning is "none".
- Phi dropped from the option banks.
- Attention-check responses removed.
- "Label-bank models scored as rankers" analysis dropped.

---

## 6. Unknowns and open decisions
- Whether distractors in v2 should also be restricted to Good-rated splits. Currently only targets are; it hasn't come
  up.
- Which models besides Claude Haiku 5.5 to run in THOR. The user once looked at OpenVLA-OFT; nothing decided. Does
  "VLA" mean a true VLA or a VLM agent? So far it's a VLM agent through OpenRouter.
- Whether part-level meshes will be used in THOR episodes (inspecting or removing single parts). Splits exist; the
  episodes use whole meshes.
- How many seeds and episodes the final study needs, and whether the embodied runs are worth their cost, given they
  score below the static runs.
- The scoring stance when the canonical is present: picking the canonical is task-appropriate. The tables report both
  target and canonical.
- `nvrd.pdf` (the NVRD paper) is untracked on purpose.
- OpenRouter credit level: check privately before big runs. Never report it.

---

## 7. Operational recipes

### Pull sheet → process regions, paint and verdicts
```bash
# 1. download the sheet as xlsx (Drive connector: download_file_content, fileId above, exportMimeType xlsx)
cd /shared/nas/data/m1/adadt2/nvrd
python3 embodied/pull_regions.py <path/to/sheet.xlsx>        # add --all to reprocess every item (rarely; changes Good items)
```
It prints the verdict summary and NEEDS FIX notes, then syncs meshes into `prolific-novel-concepts/perturbation-study/`.

### Render splits for checking (CPU, headless Chromium)
```bash
cd /shared/nas/data/m1/adadt2/nvrd/embodied/tools
../../venv_pw/bin/python render_user_parts.py <items...>   # screenshots via the site's part viewer (local http server)
../../venv/bin/python sheet_user_parts.py                   # -> user_parts_sheet.jpg here
PLAYWRIGHT_PY=/shared/nas/data/m1/adadt2/nvrd/venv_pw/bin/python ../../venv_3d/bin/python part_closeup.py <split.glb> part_01 out.png
```

### THOR runs (blender14; check the GPU owners first)
```bash
ssh -o BatchMode=yes blender14.cs.illinois.edu 'nvidia-smi --query-gpu=index,memory.used --format=csv'
ssh -o BatchMode=yes blender14.cs.illinois.edu "bash /shared/nas/data/m1/adadt2/nvrd/embodied/run_thor_b14.sh 5 static embodied/episodes/selection_v2.json" > embodied/logs_x.log 2>&1
python3 embodied/thor/analyze_v2.py   # tables
```
Keep a watchdog loop next to long runs (see Section 1).

### Episodes
`python3 embodied/episodes/build_selection_v2.py --seeds 3` (default output `selection_v2.json`; it overwrites, so
use `--out` for a new file).

### Pushing
- `nvrd`: `git add -A && git commit && git push`. The `.gitignore` keeps meshes, renders, venvs and clones out. Scan
  for keys before committing.
- `prolific-novel-concepts`: commit `perturbation-study/` changes. The site deploys from `main` via GitHub Pages in a
  minute or two. Pages use `?v=` cache-busting on js/css (bump it when editing), and `fetch(..., {cache: "no-cache"})`.

---

## 8. Gotchas
- **Background jobs**:
  - Don't wait on PIDs or `pgrep` patterns that match your own shell; wait on a log marker such as `THORDONE`.
  - `pkill -f` with a pattern that appears in your own command line kills your shell.
- **THOR**:
  - The CUDA→Vulkan device mapping cache is per host. `ai2thor/controller.py` is patched to use
    `cuda-vulkan-mapping-<hostname>.json` (`embodied/patches/ai2thor_controller_per_host_mapping.patch`); a mapping
    cached on blender09 broke blender14 with KeyError 5.
  - Use `THOR_GPU` for the device.
- **Hunyuan**: local patches are saved as diffs in `embodied/patches/`:
  - `multiview_utils` `HY_TEX_SEED`
  - an X-Part `auto_mask_api` tweak
  - `third_party/shims` (`torch_scatter` / `torch_cluster` shims)
  - On V100: two-stage P3-SAM → X-Part, sliced attention, Sonata in fp32.
- **Site**: GitHub Pages caches aggressively. If the user says a change isn't visible, check that they pushed and that
  the `?v=` was bumped.
- **Coordinates**: the review meshes (`visual_textured.glb`), the split glbs and paint strokes all share the mesh's own
  frame. THOR assets are rescaled copies (`assets/<name>/visual.glb`).
- **xlsx**: the sheet export's JSON blobs are HTML-escaped in `sharedStrings.xml` (`html.unescape`).
- The scratch folder of a session (`/tmp/claude-…/scratchpad`) is wiped between sessions. Put anything that should last
  in the repo (`embodied/tools/`) or the NAS.
- This conversation's full transcript (for archaeology) is
  `~/.claude/projects/-shared-nas-data-m1-adadt2-nvrd/e330d5f9-768a-44cd-84cc-1b00c375b668.jsonl` (about 250 MB, JSONL).
  An earlier one is `68f7dd64-…jsonl`.

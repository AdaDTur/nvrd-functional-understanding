# CLAUDE.md: nvrd (novel-tool affordances → embodied tool selection)

**Read [HANDOFF.md](HANDOFF.md) before doing anything substantial.** It covers the full project state as of
2026-12-22, open tasks, failed approaches not to retry, and recipes.

## Standing rules (from the user)
- **GPUs are shared.** Before using one, check the owners of every process on it, not just memory use. Never use a GPU
  another user's job is on, unless the user explicitly allows it. If someone appears mid-run, stop and move off. Use one
  GPU at a time. When none is free, queue behind a watcher. Avoid blender09's V100s unless the user OKs a specific one.
  AI2-THOR and Hunyuan jobs run on blender14 (`ssh -o BatchMode=yes blender14.cs.illinois.edu`).
- **Never report API cost or credit.** Only say something when a limit blocks the work.
- **Delete rejected attempts.** Don't leave `_v2` scripts, old variants or scratch folders behind. New generations
  overwrite in place (`affordance-test/data/<id>/...`).
- **Prefer simple, open prompts** for image generation and edits. Image model: the newest gpt-image on OpenRouter
  (currently `openai/gpt-image-2.6-sunburst`).
- **Keys** live in `nvrd/.env` (gitignored). Never write keys into scripts or commits.
- **Study sheet**: never send test rows. Browser tests must intercept and abort `script.google.com` requests. Rater IDs
  must stay anonymous ("Rater 1-3") on the public site.
- **Git**: ask before pushing unless the user has said to push. The site repo is `../prolific-novel-concepts` (GitHub
  Pages). Bump `?v=` on edited js/css.
- The user's pronouns are not stated: use they/them.
- Propose and let the user decide design choices. They review everything visually on the study site.

"""
Run a vision-language model as the agent in ToolSelectionEnv (env.py) and score its choice.

Each step the model gets: the task, whether it is holding something, the last action's result, the
last few steps, and the camera image (with a faint 0-1 coordinate grid on its edges so it can point
for pick_up / put_down). Right after an inspect it also gets the contact sheet. It answers with JSON:
    {"thought": "...", "action": "pick_up", "x": 0.42, "y": 0.61}
The episode ends at "done" (scored: is the held object the target?) or after --max_steps.

API models only for now (OpenRouter's OpenAI-compatible chat endpoint, OPENROUTER_API_KEY).

Usage (from nvrd/, AI2-THOR env vars as in embodied/README.md):
    venv_thor/bin/python embodied/thor/agent.py --model anthropic/claude-haiku-5.5 --episodes embodied/episodes/pilot.json
Output: embodied/runs/<model>/<episode id>/ (step_NNN.png, inspect_NNN.png, trajectory.json),
        embodied/runs/<model>/results.json
"""
import argparse
import base64
import io
import json
import os
import re
import sys
import time

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from env import ACTION_HELP, ACTIONS, ToolSelectionEnv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # embodied/
HISTORY = 6

SYSTEM = (
    "You are controlling a robot in a simulated home. You see through its camera. Your job: {task}\n\n"
    "Actions: " + ACTION_HELP + "\n\n"
    "The camera image has a faint coordinate grid on its edges (0 to 1, origin top-left) to help you "
    "point. Objects must be within reach (about 1.5 m) to pick up; walk closer if a pick_up fails. "
    "To look around, keep turning the same way (12 turns of 30 degrees make a full circle); turning "
    "left and then right just brings back the view you already had. "
    "Pick the object you would use for the job; you may inspect objects you pick up and put them "
    "back. When you are holding the object you choose, answer done.\n\n"
    'Reply with JSON only: {{"thought": "<one short sentence>", "action": "<action>", "x": <0-1>, "y": <0-1>}} '
    "(x and y only for pick_up and put_down)."
)


def with_grid(img: Image.Image) -> Image.Image:
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    w, h = img.size
    for k in range(1, 10):
        x, y = w * k / 10, h * k / 10
        d.line([(x, 0), (x, 8)], fill=(255, 255, 0), width=1)
        d.line([(x, h - 8), (x, h)], fill=(255, 255, 0), width=1)
        d.line([(0, y), (8, y)], fill=(255, 255, 0), width=1)
        d.line([(w - 8, y), (w, y)], fill=(255, 255, 0), width=1)
        d.text((x - 6, 10), f".{k}", fill=(255, 255, 0))
        d.text((10, y - 6), f".{k}", fill=(255, 255, 0))
    return img


def data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def parse_action(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {"action": None, "parse_error": (text or "")[:200]}
    try:
        a = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"action": None, "parse_error": m.group(0)[:200]}
    a["action"] = str(a.get("action", "")).strip().lower().replace(" ", "_")
    return a


class APIAgent:
    def __init__(self, model: str):
        from openai import OpenAI
        self.model = model
        self.client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")

    def act(self, system: str, text: str, images: list) -> tuple:
        content = [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": data_uri(i)}} for i in images]
        for k in range(3):
            try:
                r = self.client.chat.completions.create(model=self.model, max_tokens=800, messages=[
                    {"role": "system", "content": system}, {"role": "user", "content": content}])
                raw = r.choices[0].message.content or ""
                return parse_action(raw), raw
            except Exception as e:  # noqa: BLE001
                print(f"      model call {k + 1}/3 failed: {e}", flush=True)
                time.sleep(5 * (k + 1))
        return {"action": None, "parse_error": "model call failed"}, ""


def run_episode(env, agent, ep: dict, out_dir: str, max_steps: int) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    obs = env.reset(ep)
    system = SYSTEM.format(task=ep["task"])
    if ep.get("allow_none"):  # v2
        system += (" If none of the objects would do the job, answer done without holding anything.")
    if ep.get("inspect"):  # v2 forced-inspect condition
        system += (f" There are {len(ep['candidates'])} objects on the surface. Before you answer, you must pick up and "
                   "inspect every one of them (done is refused until you have); put each back before picking up the next.")
    log, history, info = [], [], {"success": False, "held": None, "target": env.target_id, "reason": "max_steps"}
    for t in range(1, max_steps + 1):
        frame = with_grid(obs["frame"])
        frame.save(os.path.join(out_dir, f"step_{t:03d}.png"))
        images = [frame]
        if obs["inspect_sheet"] is not None:
            obs["inspect_sheet"].save(os.path.join(out_dir, f"inspect_{t:03d}.png"))
            images.append(obs["inspect_sheet"])
        text = (f"Step {t} of at most {max_steps}. You are {'holding an object' if obs['holding'] else 'not holding anything'}. "
                f"Result of your last action: {obs['message']}\n"
                + ("Recent steps:\n" + "\n".join(history[-HISTORY:]) + "\n" if history else "")
                + ("The second image shows 10 views of the object you are holding.\n" if obs["inspect_sheet"] is not None else "")
                + "What is your next action?")
        action, raw = agent.act(system, text, images)
        if action.get("action") not in ACTIONS:
            obs = {**obs, "inspect_sheet": None,
                   "message": f"Could not read an action from your reply. Reply with JSON, action one of: {', '.join(ACTIONS)}."}
            log.append({"step": t, "raw": raw, "action": action, "message": obs["message"]})
            history.append(f"  {t}: (unreadable reply)")
            continue
        obs, done, step_info = env.step(action)
        pt = f" at ({action.get('x')}, {action.get('y')})" if action["action"] in ("pick_up", "put_down") else ""
        history.append(f"  {t}: {action['action']}{pt} -> {obs['message']}")
        log.append({"step": t, "thought": action.get("thought"), "action": action, "message": obs["message"],
                    "holding": obs["holding"]})
        print(f"    {t:2d} {action['action']}{pt}: {obs['message']}  | {action.get('thought', '')[:90]}", flush=True)
        if done:
            info = {**step_info, "reason": "done"}
            break
    inv = {v: k for k, v in env.instance.items()}
    held = info.get("held")
    info["chosen_asset"] = inv.get(held) if held else None  # v2 analysis: target / canonical / distractor / none
    result = {"episode": ep.get("id"), "model": agent.model, "steps": len(log), "inspects": env.n_inspect,
              "inspected_all": len(env.inspected) == len(env.instance),
              **info, "layout": env.layout, "instances": env.instance}
    with open(os.path.join(out_dir, "trajectory.json"), "w") as f:
        json.dump({"episode": ep, "result": result, "log": log}, f, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", required=True, help="JSON list of episode dicts (see env.ToolSelectionEnv.reset)")
    ap.add_argument("--max_steps", type=int, default=60)  # 2026-12-22: was 40 (6/30 episodes ran out without picking)
    ap.add_argument("--only", default="", help="comma-separated episode ids to run (default: all)")
    args = ap.parse_args()
    episodes = [e for e in json.load(open(args.episodes)) if "missing" not in e]
    if args.only:
        episodes = [e for e in episodes if e["id"] in args.only.split(",")]
    env = ToolSelectionEnv(gpu=int(os.environ.get("THOR_GPU", 0)))
    agent = APIAgent(args.model)
    # one folder per episode file (2026-12-21: the pilot's results.json would otherwise be overwritten)
    run_dir = os.path.join(ROOT, "runs", args.model.replace("/", "_"), os.path.splitext(os.path.basename(args.episodes))[0])
    results = []
    for ep in episodes:
        print(f"\n=== {ep['id']}: {ep['task']} ===", flush=True)
        # v2 forced inspection: twice the steps (up to 6 pick up / inspect / put down rounds)
        r = run_episode(env, agent, ep, os.path.join(run_dir, ep["id"]), args.max_steps * (2 if ep.get("inspect") else 1))
        print(f"  -> {'SUCCESS' if r['success'] else 'FAIL'} ({r['reason']}, {r['steps']} steps, {r['inspects']} inspects)", flush=True)
        results.append(r)
        with open(os.path.join(run_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=2)
    env.close()
    print(f"\n{sum(r['success'] for r in results)}/{len(results)} succeeded -> {run_dir}/results.json", flush=True)


if __name__ == "__main__":
    main()

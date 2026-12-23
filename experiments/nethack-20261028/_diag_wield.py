import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _env import load_env
load_env()
from benchmarks.nethack.adapter import *
from run_codemode import _run_code, CODE_TEMPLATE
from swaybot.llm_brain import LLMBrain
import minihack, gymnasium as gym

env = gym.make("MiniHack-Wield-Fixed-v0")
obs, _ = env.reset()
amap = build_action_map(env)
brain = LLMBrain(temperature=0.0, max_tokens=4096)
visited = set()
goal = "Walk onto the ')' weapon, pick it up (print('pickup')), then print('w') and when asked reply with the new item's slot letter (print('f') etc)."

for step in range(10):
    r = render_observation(obs)
    visited.add((r["x"], r["y"]))
    prompt = CODE_TEMPLATE.format(moves=", ".join(MOVE_NAMES), extra=", pickup, wield('w')",
        message=r["message"][:120], goal=goal)
    perception = {"task":"nethack-codemode","step":step,"max_steps":60,"messages":[{"role":"user","content":prompt}],"tool_descriptions":[]}
    action = brain.think(perception, ["final_answer"])
    code = str(action.get("args",{}).get("answer","")) if action.get("name")=="final_answer" else ""
    if "```" in code:
        parts = code.split("```"); code = parts[1] if len(parts)>1 else code
        if code.startswith("python"): code = code[6:]
    out = _run_code(code, obs["chars"], obs["blstats"], r["message"], visited)
    act = parse_action(out, amap, last_message=r["message"])
    if act is None: act = amap.get(".") or 0
    obs, reward, done, trunc, _ = env.step(act)
    msg = bytes(obs["message"]).decode("ascii", errors="replace").strip("\x00")[:60]
    print(f"step{step}: out={out!r} act={act} reward={reward:+.2f} msg={msg}", flush=True)
    if done or trunc: break
env.close()

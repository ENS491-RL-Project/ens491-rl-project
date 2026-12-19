"""
Demo recorder (prototype, outside the repo's src/).

Runs the routed hierarchy exactly as TaskRouter.run_episode does, and the W4(b)
sequential flat PPO checkpoints on the same layouts, and writes one JSON per run
with, for every env step: the rendered frame (PNG, base64), the phase
(observing / executing), the GRU's class probabilities while it is still deciding,
the executor's active stack, the action, and whether the real task is solved.

Nothing is trained. Seeds are W4(b)/W8 development layouts (210000+), never the
final test set.

Usage (from the repo root):
    python scripts/record_demo.py            # writes demo/viewer/data.js
Then open demo/viewer/index.html in a browser.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from collections import deque
from pathlib import Path

import torch
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from minigrid.core.actions import Actions  # noqa: E402
from scripts.task_roots import load_task  # noqa: E402
from src.envs.subgoal_env import NO_HOOK  # noqa: E402,F401
from src.skills.executor import Executor  # noqa: E402
from src.skills.registry import NodeRegistry  # noqa: E402
from src.skills.state import build_state_view  # noqa: E402
from src.task_detection.routing import RecognitionObserver, load_router  # noqa: E402
from src.training.node_trainer import attach_sb3_primitive_policy, execution_env_factory  # noqa: E402
from train_flat_baseline import TASKS, build_flat_ppo  # noqa: E402

GRU_CKPT = "runs/v2/gru/plan2_replay_full_s42/stage3/calibrated.pt"
ENV = {t: TASKS[t]["env"] for t in ("unlock", "doorkey", "unlockpickup")}
ACTION = [a.name for a in Actions]


def frame_png(env, tile=24) -> str:
    img = env.unwrapped.get_frame(highlight=True, tile_size=tile)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def stack_ids(executor):
    return [] if executor is None else [f.node.id for f in executor.stack]


def routed_episode(router, task, seed, names):
    """TaskRouter.run_episode, line for line, plus a per-step record."""
    goal = TASKS[task]["goal"]()
    env = execution_env_factory(ENV[task])()
    router.window.clear()
    obs, _ = env.reset(seed=seed)
    executor, root, prediction = None, None, None
    steps, observations, candidate, confirmations = 0, 0, -1, 0
    observer = RecognitionObserver(router.recognition_root)
    ended, recognition_steps = False, None
    rec = []
    while True:
        sv = build_state_view(env, steps)
        step = {"t": steps, "frame": frame_png(env), "solved": bool(goal(sv))}
        observation_action = 1
        if executor is None:
            observation_action = observer.act(obs, sv)
            router.window.append(torch.as_tensor(obs, dtype=torch.float32))
            prediction = router.model(torch.stack(tuple(router.window)))
            observations += 1
            if (prediction.task_id >= 0 and observations >= router.min_observations
                    and observer.ready):
                confirmations = confirmations + 1 if candidate == prediction.task_id else 1
                candidate = prediction.task_id
            else:
                candidate, confirmations = -1, 0
            step["phase"] = "observing"
            step["probs"] = [round(float(p), 4) for p in prediction.all_probs]
            step["stack"] = stack_ids(observer.executor)
            if confirmations >= router.confirmation_steps:
                root = router.roots[prediction.task_id]
                executor = Executor(root)
                recognition_steps = steps
                step["selected"] = names[prediction.task_id]
        else:
            step["phase"] = "executing"
        if ended:
            step["action"] = None
            rec.append(step)
            break
        action = observation_action if executor is None else executor.act(obs, sv)
        if executor is not None:
            step["stack"] = stack_ids(executor)
            step["phase"] = "executing" if "selected" not in step else "selecting"
        if action is None:
            step["action"] = None
            rec.append(step)
            break
        step["action"] = ACTION[action]
        rec.append(step)
        obs, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        if executor is not None:
            executor.observe_reward(reward)
        else:
            observer.observe_reward(0.0)
        ended = terminated or truncated
    sv = build_state_view(env, steps)
    success = bool(goal(sv))
    reached_before = next((s["solved"] for s in rec if s.get("selected")), success if root is None else None)
    env.close()
    return {
        "arm": "hierarchy", "task": task, "seed": seed, "steps": steps,
        "success": success, "selected_root": root.id if root else None,
        "selected_task": names[prediction.task_id] if root else None,
        "recognition_steps": recognition_steps,
        "solved_before_selection": reached_before,
        "records": rec,
    }


def supplied_episode(root, env_id, goal, task, seed, label):
    """Executor on a given root from the first step (how held-out scores are measured)."""
    env = execution_env_factory(env_id)()
    obs, _ = env.reset(seed=seed)
    executor = Executor(root)
    steps, rec, ended = 0, [], False
    while True:
        sv = build_state_view(env, steps)
        step = {"t": steps, "frame": frame_png(env), "solved": bool(goal(sv)), "phase": "executing"}
        if ended:
            step["action"] = None; step["stack"] = stack_ids(executor); rec.append(step); break
        action = executor.act(obs, sv)
        step["stack"] = stack_ids(executor)
        if action is None:
            step["action"] = None; rec.append(step); break
        step["action"] = ACTION[action]
        rec.append(step)
        obs, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        executor.observe_reward(reward)
        ended = terminated or truncated
    success = bool(goal(build_state_view(env, steps)))
    env.close()
    return {"arm": "supplied", "label": label, "task": task, "env_id": env_id, "seed": seed,
            "steps": steps, "success": success, "selected_root": root.id, "records": rec}


def flat_episode(policy_state, stage_label, task, seed):
    node = build_flat_ppo(task)
    attach_sb3_primitive_policy(node, ENV[task], NO_HOOK)
    node.policy.load_state_dict(policy_state)
    goal = TASKS[task]["goal"]()
    env = execution_env_factory(ENV[task])()
    obs, _ = env.reset(seed=seed)
    executor = Executor(node)
    steps, rec, ended = 0, [], False
    while True:
        sv = build_state_view(env, steps)
        step = {"t": steps, "frame": frame_png(env), "solved": bool(goal(sv)),
                "phase": "flat", "stack": [stage_label]}
        if ended:
            step["action"] = None; rec.append(step); break
        action = executor.act(obs, sv)
        if action is None:
            step["action"] = None; rec.append(step); break
        step["action"] = ACTION[action]
        rec.append(step)
        obs, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        executor.observe_reward(reward)
        ended = terminated or truncated
    success = bool(goal(build_state_view(env, steps)))
    env.close()
    return {"arm": "flat", "flat_stage": stage_label, "task": task, "seed": seed,
            "steps": steps, "success": success, "records": rec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "demo/viewer/data.js"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[210000, 210001, 210002])
    ap.add_argument("--flat-seed", type=int, default=42)
    args = ap.parse_args()

    registry = NodeRegistry(REPO / "runs/v2")

    def root_for_name(name):
        node, tmp, _, _ = load_task(name, registry)
        tmp.close()
        return node

    ckpt = torch.load(REPO / GRU_CKPT, map_location="cpu", weights_only=True)
    names = list(ckpt["task_names"])
    router = load_router(REPO / GRU_CKPT, root_for_name)

    flat_dir = REPO / f"runs/v2/baselines/w4b_s{args.flat_seed}"
    flat = {
        "flat after stage 2 (DoorKey)": torch.load(flat_dir / "stage2_doorkey.pt", weights_only=True),
        "flat after stage 3 (UnlockPickup)": torch.load(flat_dir / "stage3_unlockpickup.pt", weights_only=True),
    }

    episodes = []
    for seed in args.seeds:
        for task in ("unlock", "doorkey", "unlockpickup"):
            ep = routed_episode(router, task, seed, names)
            episodes.append(ep)
            print(f"hier  {task:13s} seed {seed}: success={ep['success']} root={ep['selected_root']} "
                  f"recog={ep['recognition_steps']} steps={ep['steps']} solved_before={ep['solved_before_selection']}",
                  flush=True)
            for label, state in flat.items():
                fe = flat_episode(state, label, task, seed)
                episodes.append(fe)
                print(f"flat  {task:13s} seed {seed}: {label}: success={fe['success']} steps={fe['steps']}", flush=True)

    extra = [
        ("doorkey", ENV["doorkey"], 210000, "Root given: solve_doorkey, full depth"),
        ("unlockpickup", ENV["unlockpickup"], 210000, "Root given: unlock_pickup, full depth"),
        ("unlockpickup", "MiniGrid-BlockedUnlockPickup-v0", 210000, "Limit: a ball blocks the door (BlockedUnlockPickup)"),
        ("doorkey", "MiniGrid-DoorKey-8x8-v0", 210000, "Limit check: bigger map (DoorKey 8x8)"),
        ("doorkey", "MiniGrid-DoorKey-16x16-v0", 210000, "Limit check: much bigger map (DoorKey 16x16)"),
    ]
    for task, env_id, seed, label in extra:
        root = router.roots[names.index(task)]
        ep = supplied_episode(root, env_id, TASKS[task]["goal"](), task, seed, label)
        episodes.append(ep)
        print(f"given {env_id:32s} seed {seed}: success={ep['success']} steps={ep['steps']}", flush=True)

    meta = {"gru_checkpoint": GRU_CKPT, "task_names": names, "flat_seed": args.flat_seed,
            "layout_seeds": args.seeds, "note": "development layouts (W4(b)/W8 block 210000+); final test seeds untouched"}
    compact = []
    for i, e in enumerate(episodes):
        recs = [{"f": r["frame"], "p": r.get("phase"), "s": r.get("stack", []), "a": r.get("action"),
                 "ok": r["solved"], **({"pr": r["probs"]} if "probs" in r else {}),
                 **({"sel": r["selected"]} if "selected" in r else {})} for r in e["records"]]
        compact.append({**{k: v for k, v in e.items() if k != "records"}, "id": i, "r": recs})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("window.DEMO=" + json.dumps({"meta": meta, "episodes": compact},
                                                         separators=(",", ":")) + ";\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""
Live demo server (evaluation, plus one optional live training of a composite).

Serves demo/viewer/ and a small JSON API the viewer uses when it is opened from this server:

  GET  /api/ping                                  -> what the server can do
  GET  /api/run?arm=system|flat|added&task=T&seed=S
        system: the routed system (shared opening, GRU, frozen roots), as TaskRouter.run_episode
        flat:   the W4(b) flat PPO, seed 42, after its UnlockPickup stage (stage 3)
        added:  the composite trained live by /api/add_task (DoorKey only)
  POST /api/add_task                              -> declares DoorKey from its subgoals and trains its
        top-level skill over four frozen skills in a throw-away registry (composite first, as
        scripts/run_growth_pilot.py does). The registry and the training archive (ENS491_RUNS_ROOT)
        live in a temp folder removed on exit; nothing is written to runs/.

Guards: final test seeds (docs/protocols/final_test_v1.json) are refused; seeds must be 0..2**31-1.

Usage (from the repo root):
    python scripts/demo_server.py            # then open http://localhost:8000
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import random
import shutil
import signal
import sys
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from record_demo import (  # noqa: E402
    ENV, GRU_CKPT, flat_episode, routed_episode, supplied_episode,
)
from scripts.collect_gru_ppo_rollouts import load_policy  # noqa: E402
from scripts.task_roots import load_task  # noqa: E402
from src.skills.predicates import door_locked, on_goal_tile  # noqa: E402
from src.skills.registry import NodeRegistry  # noqa: E402
from src.task_detection.routing import load_router  # noqa: E402
from src.training.lifecycle import SkillLifecycle, TaskSpec  # noqa: E402
from train_flat_baseline import TASKS  # noqa: E402

VIEWER = REPO / "demo" / "viewer"
FINAL = REPO / "docs" / "protocols" / "final_test_v1.json"
TASK_NAMES = {"unlock": "Unlock", "doorkey": "DoorKey", "unlockpickup": "UnlockPickup"}


def compact(ep: dict) -> dict:
    """The viewer's record format (same as data.js)."""
    recs = [{"f": r["frame"], "p": r.get("phase"), "s": r.get("stack", []), "a": r.get("action"),
             "ok": r["solved"], **({"pr": r["probs"]} if "probs" in r else {}),
             **({"sel": r["selected"]} if "selected" in r else {})} for r in ep["records"]]
    return {**{k: v for k, v in ep.items() if k != "records"}, "r": recs}


class Demo:
    def __init__(self, flat_seed: int = 42):
        self.lock = threading.Lock()          # one episode or training at a time
        self.registry = NodeRegistry(REPO / "runs/v2")
        ckpt = torch.load(REPO / GRU_CKPT, map_location="cpu", weights_only=True)
        self.names = list(ckpt["task_names"])
        self.router = load_router(REPO / GRU_CKPT, self._root_for_name)
        self.flat_state = torch.load(REPO / f"runs/v2/baselines/w4b_s{flat_seed}/stage3_unlockpickup.pt",
                                     weights_only=True)
        self.flat_label = f"flat after stage 3 (UnlockPickup), seed {flat_seed}"
        raw = json.loads(FINAL.read_text())["seeds"]
        self.final = set(int(s) for s in (raw if isinstance(raw, list) else raw.values()))
        self.added = None                      # node trained live
        self.added_info = None
        self.tmp = Path(tempfile.mkdtemp(prefix="ens491-live-"))
        # Training archives (run_store) go to the temp folder too, never to runs/training.
        os.environ["ENS491_RUNS_ROOT"] = str(self.tmp / "training_runs")

    def _root_for_name(self, name):
        node, tmp, _, _ = load_task(name, self.registry)
        tmp.close()
        return node

    def check_seed(self, seed: int):
        if not 0 <= seed < 2 ** 31:
            raise ValueError("seed must be between 0 and 2147483647")
        if seed in self.final:
            raise ValueError("this seed belongs to the final test set and is never used in the demo")

    def run(self, arm: str, task: str, seed: int) -> dict:
        if task not in TASK_NAMES:
            raise ValueError("unknown task")
        self.check_seed(seed)
        with self.lock:
            if arm == "system":
                ep = routed_episode(self.router, task, seed, self.names)
            elif arm == "flat":
                ep = flat_episode(self.flat_state, self.flat_label, task, seed)
            elif arm == "added":
                if self.added is None:
                    raise ValueError("add the task first")
                if task != "doorkey":
                    raise ValueError("the live-added skill is a DoorKey skill")
                ep = supplied_episode(self.added, ENV["doorkey"], TASKS["doorkey"]["goal"](), task, seed,
                                      "Live-added DoorKey skill")
            else:
                raise ValueError("unknown arm")
        ep["live"] = True
        return compact(ep)

    def add_task(self, train_seed: int) -> dict:
        with self.lock:
            unlock, env, _, _ = load_policy("unlock_door", self.registry)
            env.close()
            goal, env, _, _ = load_policy("go_to_goal", self.registry)
            env.close()
            children = [*unlock.children, goal, unlock]
            spec = TaskSpec(task_id="doorkey", name="live_doorkey", env_ids=(ENV["doorkey"],),
                            goal=on_goal_tile(), initiation=door_locked(), timeout=360, seed=train_seed)
            where = self.tmp / f"run{int(time.time() * 1000)}"
            t0 = time.perf_counter()
            result = SkillLifecycle(NodeRegistry(where)).run(spec, children, "composite_first")
            wall = round(time.perf_counter() - t0, 1)
            attempt = result["record"]["attempts"][-1] if result["record"]["attempts"] else {}
            report = attempt.get("report", {})
            info = {
                "state": result["state"], "wall_seconds": wall, "train_seed": train_seed,
                "skill": result["root"].id if result["root"] is not None else None,
                "children": [c.id for c in children],
                "spec": {"task": "DoorKey", "goal": "agent stands on the goal square",
                         "start": "the door is locked", "timeout_steps": 360,
                         "may_use": [c.id.split(" ", 1)[1] for c in children]},
                "own_env_steps": report.get("env_steps_own"), "stable": report.get("stable"),
                "note": "wall time includes the 50-episode acceptance check on held-out layouts",
                "heldout": ((result["root"].meta.get("heldout") or {}) if result["root"] is not None else {}),
            }
            if result["root"] is not None:
                self.added, self.added_info = result["root"], info
            return info


def make_handler(demo: Demo):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(VIEWER), **k)

        def log_message(self, fmt, *args):
            sys.stderr.write("demo: " + fmt % args + "\n")

        def _json(self, code: int, body: dict):
            data = json.dumps(body, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            if not url.path.startswith("/api/"):
                return super().do_GET()
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/api/ping":
                    return self._json(200, {"ok": True, "tasks": TASK_NAMES, "arms": ["system", "flat", "added"],
                                            "flat_label": demo.flat_label, "added": demo.added_info,
                                            "random_seed": random.randrange(300000, 400000)})
                if url.path == "/api/run":
                    seed = int(q.get("seed", "0"))
                    return self._json(200, demo.run(q.get("arm", "system"), q.get("task", "doorkey"), seed))
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            return self._json(404, {"error": "unknown endpoint"})

        def do_POST(self):
            if urlparse(self.path).path != "/api/add_task":
                return self._json(404, {"error": "unknown endpoint"})
            try:
                return self._json(200, demo.add_task(train_seed=random.randrange(1000, 9000)))
            except Exception as e:  # report, do not crash the demo
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    torch.set_num_threads(1)
    print("loading frozen skills and the recogniser ...", flush=True)
    demo = Demo()
    # Remove the temp folder however the server stops (Ctrl+C, window closed, terminate).
    atexit.register(shutil.rmtree, demo.tmp, True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(demo))
    print(f"demo ready: http://localhost:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(demo.tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

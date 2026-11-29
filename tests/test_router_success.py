"""A routed episode's root goal and the real task's success are different facts."""

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from scripts.collect_gru_ppo_rollouts import RUNS, load_policy  # noqa: E402
from src.skills.registry import NodeRegistry  # noqa: E402
from src.task_detection.gru_identifier import GRUTaskIdentifier  # noqa: E402
from src.task_detection.routing import TaskRouter  # noqa: E402
from src.training.node_trainer import execution_env_factory  # noqa: E402
from train_primitives import DOORKEY  # noqa: E402


def test_wrong_root_reaches_its_goal_without_solving_the_task():
    reg = NodeRegistry(RUNS)
    unlock, unlock_env, _, _ = load_policy("unlock_door", reg)
    doorkey, doorkey_env, _, _ = load_policy("solve_doorkey", reg)
    unlock_env.close(); doorkey_env.close()
    model = GRUTaskIdentifier(num_tasks=2)
    with torch.no_grad():                      # always confident in task 0 = the wrong root
        model.head.weight.zero_()
        model.head.bias.copy_(torch.tensor([10., -10.]))
    router = TaskRouter(model.eval(), {0: unlock, 1: doorkey}, seq_len=1)
    env = execution_env_factory(DOORKEY)()
    try:
        results = [router.run_episode(env, s, task_goal=doorkey.goal) for s in range(60)]
    finally:
        env.close()
    assert all(r["selected_root"] == unlock.id and r["predicted_task"] == 0 for r in results)
    # The door opens (the wrong root's goal) in some episodes; none of them solves DoorKey.
    opened = [r for r in results if r["root_goal_reached"]]
    assert opened, "no episode opened the door; pick other seeds"
    assert not any(r["task_success"] for r in opened)
    assert router.run_episode(env_for := execution_env_factory(DOORKEY)(), 0)["task_success"] is None
    env_for.close()

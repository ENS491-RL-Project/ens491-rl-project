"""Known curriculum tasks and their frozen execution roots."""
from src.training.node_trainer import execution_env_factory

TASK_POLICIES = {
    "unlock": "unlock_door",
    "doorkey": "solve_doorkey",
    "unlockpickup": "unlock_pickup",
}


def load_task(name, registry):
    from scripts.collect_gru_ppo_rollouts import load_policy
    from scripts.h7_nodes import UNLOCKPICKUP, load_unlock_pickup

    if name == "unlockpickup":
        node = load_unlock_pickup(registry, verbose=False)[-1]
        return node, execution_env_factory(UNLOCKPICKUP)(), "hierarchical", UNLOCKPICKUP
    return load_policy(TASK_POLICIES.get(name, name), registry)

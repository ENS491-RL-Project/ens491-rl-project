from types import SimpleNamespace

from src.skills.node import NEVER, SkillNode
from src.task_detection.routing import TaskRouter
from src.training.node_trainer import execution_env_factory
from src.types import NodeStatus


def test_unknown_predictions_end_at_external_limit_without_a_root():
    class Unknown:
        num_tasks = 1

        def __call__(self, observations):
            return SimpleNamespace(task_id=-1, confidence=0.2)

    node = SkillNode("unselected", goal=NEVER)
    node.status = NodeStatus.FROZEN
    node.policy = object()
    router = TaskRouter(Unknown(), {0: node}, 10)
    env = execution_env_factory("MiniGrid-Unlock-v0")()
    env.unwrapped.max_steps = 8
    try:
        result = router.run_episode(env, 1, task_goal=NEVER)
        assert result["steps"] == 8
        assert result["selected_root"] is None
        assert result["recognition_steps"] is None
        assert result["task_success"] is False
        assert result["trace"] == []
    finally:
        env.close()

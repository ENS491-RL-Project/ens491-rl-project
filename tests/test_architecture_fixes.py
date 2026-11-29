import gymnasium as gym
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from src.envs.subgoal_env import SubgoalEnv, randomize_carrying
from src.envs.obs import apply_obs_pipeline
from src.skills.node import SkillNode
from src.skills.registry import NodeRegistry, SpecMismatch
from src.training.node_trainer import attach_sb3_primitive_policy, load_frozen_primitive
from src.task_detection.gru_identifier import GRUTaskIdentifier
from src.task_detection.routing import load_router
from src.types import NodeStatus

ENV = "MiniGrid-Unlock-v0"


@pytest.mark.parametrize("budget,external,bootstrap", [(1, 10, False), (10, 1, True)])
def test_sb3_bootstraps_only_external_cutoffs(budget, external, bootstrap):
    node = SkillNode("test", timeout=budget)
    vec = DummyVecEnv([lambda: apply_obs_pipeline(SubgoalEnv(
        gym.make(ENV, max_episode_steps=external), node))])
    try:
        vec.reset()
        _, rewards, done, info = vec.step([0])
        assert done[0] and rewards[0] == 0 and not info[0]["subgoal_reached"]
        assert info[0]["TimeLimit.truncated"] == bootstrap
    finally:
        vec.close()


def test_carrying_probability_endpoints():
    env = gym.make(ENV)
    try:
        for prob in (0, 1):
            for seed in range(10):
                env.reset(seed=seed)
                randomize_carrying(prob)(env)
                assert (env.unwrapped.carrying is not None) == bool(prob)
    finally:
        env.close()


def test_lateral_checkpoint_reloads_source_and_refuses_replacement(tmp_path):
    from types import SimpleNamespace
    registry = NodeRegistry(tmp_path)
    source = SkillNode("source", env_ids=[ENV])
    target = SkillNode("target", env_ids=[ENV], lateral_sources=[source])
    attach_sb3_primitive_policy(source, ENV)
    attach_sb3_primitive_policy(target, ENV, lateral_source=SimpleNamespace(policy=source.policy.sb3_policy))
    for node in (source, target):
        node.status = NodeStatus.STABLE
        node.freeze()
        registry.save(node)
    fresh_source = SkillNode("source", env_ids=[ENV])
    fresh = SkillNode("target", env_ids=[ENV], lateral_sources=[fresh_source])
    load_frozen_primitive(fresh, registry, ENV)
    assert fresh_source.frozen and fresh.frozen
    assert fresh.policy.sb3_policy.mlp_extractor.lateral_source_column.policy is fresh_source.policy.sb3_policy
    observations = torch.linspace(0, 1, 147 * 8).reshape(8, 147)
    with torch.no_grad():
        expected = target.policy.sb3_policy.get_distribution(observations).distribution.probs
        actual = fresh.policy.sb3_policy.get_distribution(observations).distribution.probs
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with torch.no_grad():
        next(fresh_source.policy.parameters()).add_(1)
    with pytest.raises(SpecMismatch, match="lateral source weights"):
        load_frozen_primitive(fresh, registry, ENV)


def test_carrying_probability_intermediate_is_seeded():
    env = gym.make(ENV)
    def sample():
        outcomes = []
        for seed in range(400):
            env.reset(seed=seed)
            randomize_carrying(0.25)(env)
            outcomes.append(env.unwrapped.carrying is not None)
        return outcomes
    try:
        first = sample()
        assert first == sample()
        assert 0.18 < sum(first) / len(first) < 0.32
    finally:
        env.close()


@pytest.mark.parametrize("damage", ["source_missing", "legacy"])
def test_lateral_dependency_damage_is_rejected(tmp_path, damage):
    import json
    from types import SimpleNamespace
    registry = NodeRegistry(tmp_path)
    source = SkillNode("source", env_ids=[ENV])
    target = SkillNode("target", env_ids=[ENV], lateral_sources=[source])
    attach_sb3_primitive_policy(source, ENV)
    attach_sb3_primitive_policy(target, ENV, lateral_source=SimpleNamespace(policy=source.policy.sb3_policy))
    for node in (source, target):
        node.status = NodeStatus.STABLE
        node.freeze()
        registry.save(node)
    if damage == "source_missing":
        (registry.node_dir(source.id) / "policy_state_dict.pt").unlink()
        expected = FileNotFoundError
    else:
        path = registry.node_dir(target.id) / "meta.json"
        meta = json.loads(path.read_text())
        meta.pop("lateral_policy_sha256")
        path.write_text(json.dumps(meta))
        expected = SpecMismatch
    fresh = SkillNode("target", env_ids=[ENV], lateral_sources=[SkillNode("source", env_ids=[ENV])])
    with pytest.raises(expected):
        load_frozen_primitive(fresh, registry, ENV)


def test_live_routes_using_checkpoint_label_order(tmp_path):
    from scripts.collect_gru_ppo_rollouts import load_policy, RUNS
    from src.training.node_trainer import execution_env_factory
    model = GRUTaskIdentifier(num_tasks=2)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(torch.tensor([-10., 10.]))
    path = tmp_path / "gru.pt"
    torch.save(dict(model_state_dict=model.state_dict(), obs_dim=147, hidden_size=64,
                    seq_len=10, num_tasks=2, task_names=["doorkey", "unlock"]), path)
    def load(name):
        node, env, _, _ = load_policy({"unlock": "unlock_door", "doorkey": "solve_doorkey"}[name],
                                      NodeRegistry(RUNS))
        env.close()
        return node
    router = load_router(path, load)
    env = execution_env_factory(ENV)()
    try:
        result = router.run_episode(env, 42)
        assert result["task_id"] == 1 and result["root"] == "{1,1} unlock_door"
        assert result["steps"] and result["trace"]
    finally:
        env.close()

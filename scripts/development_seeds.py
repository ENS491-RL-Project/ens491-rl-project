"""Allocate disjoint development seed ranges outside recorded and final-test seeds."""
import json
import random
import subprocess
from pathlib import Path


def integers(value):
    if isinstance(value, bool):
        return set()
    if isinstance(value, int):
        return {value}
    if isinstance(value, list):
        found = set().union(*(integers(v) for v in value)) if value else set()
        return found
    if isinstance(value, dict):
        found = set().union(*(integers(v) for v in value.values())) if value else set()
        seeds = value.get("seeds")
        if isinstance(seeds, list) and len(seeds) == 2 and all(isinstance(v, int) for v in seeds):
            if 0 <= seeds[1] - seeds[0] <= 100_000:
                found.update(range(seeds[0], seeds[1] + 1))
        if isinstance(value.get("seed_base"), int):
            count = value.get("n_episodes", value.get("episodes_per_task", value.get("n", 500)))
            if isinstance(count, int) and 0 < count <= 100_000:
                found.update(range(value["seed_base"], value["seed_base"] + count))
        return found
    return set()


def create(path):
    excluded = set()
    for root in (Path("runs/v2"), Path("data/gru"), Path("docs/protocols")):
        for source in sorted(root.rglob("*.json")):
            excluded.update(integers(json.loads(source.read_text())))
    final = subprocess.check_output(["git", "show",
        "origin/feat/final-test-protocol:docs/protocols/final_test_v1.json"], text=True)
    excluded.update(integers(json.loads(final)))
    candidates = list(range(110000, 200000, 1000))
    random.Random(20261129).shuffle(candidates)
    counts = dict(skill_eval=500, gru_collection=500, gru_test=100, gru_stream=100,
                  ae_collection=500, ae_test=500, growth_eval=100, cost_eval=500)
    result = {}
    for phase, count in counts.items():
        base = next(base for base in candidates if not set(range(base, base+count)) & excluded)
        seeds = list(range(base, base+count))
        excluded.update(seeds)
        result[phase] = dict(seed_base=base, count=count, seeds=seeds)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(result, stream, indent=2)
    return result


if __name__ == "__main__":
    print({k: v["seed_base"] for k, v in create(Path("runs/v2/development_plan_seeds.json")).items()})

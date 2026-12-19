"""
H-6.7: re-evaluate every FROZEN node and check it reproduces its recorded score.

[A: F26] This is a **bug guard, not evidence.** Freezing clears `requires_grad`
and nothing ever writes to a frozen node's weights, so retention is true by
construction and a "100% retention" result says nothing about continual
learning. What it does catch is the failure mode that would quietly invalidate
every downstream number: a checkpoint that loads into the wrong network shape, a
`spec_hash` that matches while the reset hook or observation pipeline has
drifted, or a registry that silently skips the state dict.

So the assertion is not "the score is still good" but "the score is still
*identical*". Any difference at all is a bug in the loading path.

Run after every task that trains or freezes anything.

Usage:  python scripts/eval_regression.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.envs.subgoal_env import NO_HOOK, two_keys  # noqa: E402
from src.skills.registry import NodeRegistry  # noqa: E402
from src.training.evaluation import heldout_seeds  # noqa: E402
from src.training.node_trainer import (  # noqa: E402
    execution_env_factory,
    load_frozen_composite,
    load_frozen_primitive,
    pooled_eval_fn,
)
from src.types import NodeStatus  # noqa: E402
from train_choice_task import (  # noqa: E402
    COLORS,
    build_t11,
    choice_specs,
    open_door_tk_spec,
)
from h7_nodes import UNLOCKPICKUP, build_unlock_pickup, h7_primitive_specs  # noqa: E402
from pickup_box_spec3 import spec3  # noqa: E402
from train_primitives import DOORKEY, UNLOCK, build_node, specs  # noqa: E402
from train_solve_doorkey import build_t5  # noqa: E402
from train_unlock_door import build_t3  # noqa: E402

RUNS = REPO / "runs" / "v2"
N_EVAL = 50

# Every frozen node this sweep must cover. A node that fails to load or is not evaluated is a
# failure, never a SKIP: its parents would silently drop out of the sweep with it.
EXPECTED_NODES = frozenset({
    "{0,1} get_key", "{0,2} open_door", "{0,3} go_to_goal", "{0,4} pickup_box",
    "{0,6} get_key_yellow", "{0,7} get_key_blue", "{0,8} open_door_tk", "{0,9} drop_held",
    "{1,1} unlock_door", "{2,1} solve_doorkey", "{2,2} unlock_pickup",
})
# Registered without a recorded held-out score (decision 0014 froze it from a fixed-budget final
# model); every other node must carry one or the comparison is empty.
NO_RECORD_OK = frozenset({"{0,4} pickup_box"})


def primitive(registry, name, spec):
    node = build_node(spec)
    load_frozen_primitive(node, registry, spec["env_ids"][0], spec["hook"])
    return node, spec["env_ids"], spec["hook"]


def load_library(registry, skipped=None):
    """Every FROZEN node as (node, env_ids, hook, composite): primitives first, then composites, children first."""
    library = []
    nodes = {}
    if skipped is None:
        skipped = []   # (node id or name, error); the caller passes its own list to report skips

    # ---- primitives ---------------------------------------------------
    all_specs = dict(specs())
    all_specs.update(choice_specs())
    # [H-6.8] open_door_tk is FROZEN and was missing from this sweep, so the
    # harness reported 7 of 8 nodes and called it 7 of 7. It is not in
    # choice_specs() because it has its own env list and hook.
    all_specs["open_door_tk"] = open_door_tk_spec()
    # [H-7a.4] The amendment-1 primitives. move_blocker is H-7b: never trained,
    # so it is not listed (a SKIP line would only be noise).
    h7 = h7_primitive_specs()
    all_specs["drop_held"] = h7["drop_held"]
    # The registered pickup_box is spec 3 (decision 0011); h7["pickup_box"] is spec 2 and
    # was skipped with SpecMismatch, which also dropped {2,2} unlock_pickup from the sweep.
    try:
        all_specs["pickup_box"] = spec3(registry)[0]
    except Exception as exc:   # spec3 loads the unlock graph; a missing child must not hide the report
        print(f"SKIP pickup_box (spec 3): {type(exc).__name__}: {exc}")
        skipped.append(("{0,4} pickup_box", f"{type(exc).__name__}: {exc}"))
    for name, spec in all_specs.items():
        try:
            node, env_ids, hook = primitive(registry, name, spec)
        except Exception as exc:
            print(f"SKIP {name}: {type(exc).__name__}: {exc}")
            skipped.append((spec["node_id"], f"{type(exc).__name__}: {exc}"))
            continue
        nodes[name] = node
        library.append((node, env_ids, hook, False))

    # ---- composites, children first ------------------------------------
    composites = []
    if {"get_key", "open_door"} <= set(nodes):
        t3 = build_t3([nodes["get_key"], nodes["open_door"]])
        composites.append((t3, [UNLOCK], NO_HOOK))
        if "go_to_goal" in nodes:
            composites.append((build_t5(t3, nodes["go_to_goal"]), [DOORKEY], NO_HOOK))
        # [H-7a.4] T7 reuses the same t3 object, so it is loaded after t3 below
        # (composites are loaded in list order, children first).
        if {"drop_held", "pickup_box"} <= set(nodes):
            composites.append((build_unlock_pickup(t3, nodes["drop_held"], nodes["pickup_box"]),
                               [UNLOCKPICKUP], NO_HOOK))
    if {"get_key_yellow", "get_key_blue", "open_door_tk"} <= set(nodes):
        composites.append((
            build_t11([nodes["get_key_yellow"], nodes["get_key_blue"],
                       nodes["open_door_tk"]]),
            [DOORKEY], two_keys(COLORS),
        ))

    for node, env_ids, hook in composites:
        try:
            load_frozen_composite(node, registry, env_ids[0], hook)
        except Exception as exc:
            print(f"SKIP {node.id}: {type(exc).__name__}: {exc}")
            skipped.append((node.id, f"{type(exc).__name__}: {exc}"))
            continue
        library.append((node, env_ids, hook, True))
    return library


def main() -> int:
    rows = []
    skipped = []   # (node id or name, error), filled by load_library
    for node, env_ids, hook, composite in load_library(NodeRegistry(RUNS), skipped):
        res = pooled_eval_fn(node, env_ids, hook, n_episodes=N_EVAL,
                             seed_base=heldout_seeds(1)[0],
                             **({"env_factory_fn": execution_env_factory} if composite else {}))()
        rows.append((node, res, node.meta.get("heldout", {}).get("success_rate")))

    # ---- report --------------------------------------------------------
    print(f"\n{'node':<24}{'n':>3}{'recorded':>10}{'now':>8}{'delta':>8}   status")
    print("-" * 64)
    out, drift = [], []
    for node, res, recorded in rows:
        now = round(res.success_rate, 4)
        delta = None if recorded is None else round(now - recorded, 4)
        ok = recorded is None or abs(now - recorded) < 1e-9
        status = "no record" if recorded is None else ("ok" if ok else "DRIFT")
        print(f"{node.id:<24}{node.n:>3}"
              f"{'-' if recorded is None else f'{recorded:>10.3f}'}"
              f"{now:>8.3f}{'-' if delta is None else f'{delta:>8.3f}'}   {status}")
        out.append({"node": node.id, "n": node.n, "status": node.status.value,
                    "spec_hash": node.spec_hash(), "recorded": recorded,
                    "now": now, "delta": delta, **res.as_dict()})
        if not ok:
            drift.append((node.id, recorded, now))

    path = RUNS / "regression.json"
    path.write_text(json.dumps({"n_eval": N_EVAL, "rows": out}, indent=2),
                    encoding="utf-8")
    print(f"\nwrote {path.relative_to(REPO)}")

    # Coverage: the sweep passes only if every expected node was evaluated and has a reference.
    covered = {node.id for node, _, _ in rows}
    missing = sorted(EXPECTED_NODES - covered)
    unreferenced = sorted(node.id for node, _, rec in rows
                          if rec is None and node.id not in NO_RECORD_OK)
    if missing or unreferenced:
        print("\nREGRESSION FAILED -- incomplete coverage:")
        for node_id in missing:
            why = next((e for n, e in skipped if n == node_id), "not evaluated")
            print(f"  not evaluated: {node_id} ({why})")
        if missing:
            print(f"  nodes that did not run (parents of a failed child included): {missing}")
        for node_id in unreferenced:
            print(f"  no recorded held-out score: {node_id}")
    coverage_failed = bool(missing or unreferenced)

    if drift:
        print("\nREGRESSION FAILED -- a frozen node's score changed. Frozen weights "
              "cannot change, so this is a bug in the loading path, not drift:")
        for node_id, was, now in drift:
            print(f"  {node_id}: recorded {was:.3f}, now {now:.3f}")
        return 1
    if coverage_failed:
        return 1
    print(f"\nREGRESSION PASSED: {len(rows)} frozen nodes reproduce their recorded "
          "scores exactly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

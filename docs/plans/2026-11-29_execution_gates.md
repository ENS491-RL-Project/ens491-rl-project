# Robust library and continual recognition execution

Implements the user-approved ENS491 development plan. Commits and PRs are deferred.
Primitive seeds are 42–44. The new key candidate has a one-million-step cap, eight envs,
20k evaluation interval and the existing PPO/stability configuration. Four equally weighted
contexts are Unlock, DoorKey, Blocked start and Blocked after a uniformly selected learned
move_blocker maker (42–44). Key/door colours are uniform over all six colours.

The original get_key_b recipe is rejected by its recorded home and handoff gates. The new
candidate has a distinct identity and pins the reset makers' weight hashes in its hook spec.
Existing pooled evaluation produces 48 episodes for the four context entries when n_eval=50,
using the trainer's existing allocation rule. Success and Wilson thresholds are unchanged.

Each candidate is scored on 500 reserved development seeds per context, with per-colour,
carrying-state and failure summaries. Training stability and every row's success >=0.90
are both required. A failed candidate prevents training its dependent primitives/composites.
Independent recognition, AE and lifecycle work continues using the existing frozen library,
with that observer version pinned. New observer deployment requires recollection and retesting.

Seeds are allocated in runs/v2/development_plan_seeds.json, excluding recorded integer seeds,
recorded seed ranges and decision 0015's reserved manifest. Existing stopping/heldout seeds
remain part of the standard trainer. Development test ranges are distinct across phases.

GRU comparisons use full/100/25 old-task episode replay, fixed update counts, separate
temperature/threshold calibration groups and unseen tests. Streaming changes environments
every 120 steps without notifying the router. Three confident new-label predictions switch
roots; five uncertain predictions start the common observer. Report stable-segment identity
and p95 switch latency including unrecognised segments as timeouts.

AE uses leave-one-task-out shared/per-task reconstruction models, known-only training and
mean+2*std calibration. Novelty triggers require AUC>=0.90, known FPR<=0.05 and TPR>=0.80.
Growth lifecycle tests can run with manually supplied TaskSpec before automatic triggering.
T9a/T9b and five-seed cost comparisons require passing library gates. Final reserved tests
require decision 0015 acceptance and a locked candidate manifest.

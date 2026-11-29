# Development execution and acceptance gates

The user-approved plan was executed with candidate budgets and independent development seed
ranges. Commit/PR work remains deferred. The aggregate record is
[`development_plan_summary.json`](../../runs/v2/development_plan_summary.json).

## Current outcome

| Workstream | Implemented and measured | Acceptance |
|---|---|---|
| Mixed key candidate | Three PPO seeds, archived policies, six 500-episode context tests per seed | Real-handoff gate fails on every seed |
| Dependent door/goal/composite candidates | Dependency gate evaluated | Waiting for a passing key library |
| GRU replay and calibration | Full/100/25 replay, matched update budgets, three seeds, separate validation calibration partitions | Full replay passes episode tests. Bounded replay misses retention/new-task criteria |
| Continuous routing | Hidden 120-step source changes, persistent observation window, root interruption, uncertainty observer fallback | Stable-segment identity remains below 0.90 |
| AE novelty | Three leave-one-task-out folds, shared/per-task AEs, three seeds and four scene variants | Joint novelty gate fails |
| Lifecycle/growth | Persistent registration, deduplication, checkpoint recovery, budget failure, two growth orders | Manual DoorKey growth solves 100/100 on both arms and all three seeds |
| T9a/T9b and five-seed amortisation | Counter and cost-summary code prepared | Waiting for the robust-library gate |
| Reserved final test | Seed exclusion checked | Decision 0015 remains Proposed |

## 1. Mixed key candidate

`scripts/train_robust_skills.py` declares a new `{0,12} get_key_robust` identity. It uses the existing
PPO, normalisation and stability logic. The intended reset mixture gives equal weight to Unlock,
DoorKey, Blocked starts and Blocked handoffs. The three learned move_blocker makers are sampled
uniformly, and their weight hashes are included in the hook specification. Colours are uniform.
Failed reset-maker executions are rejected by the existing reset protocol, so handoff rows are
conditional on a successful maker.

| Training seed | Steps to STABLE | Unlock | DoorKey | Blocked start | Handoff 42 | Handoff 43 | Handoff 44 |
|---|---|---|---|---|---|---|---|
| 42 | 520,000 | 0.966 | 0.996 | 0.964 | 0.860 | 0.872 | 0.878 |
| 43 | 580,000 | 0.942 | 0.982 | 0.830 | 0.722 | 0.702 | 0.628 |
| 44 | 800,000 | 0.896 | 0.978 | 0.850 | 0.772 | 0.830 | 0.786 |

Each context row has 500 fresh seeds, 192000–192499. The existing pooled callback scores 48
episodes for four env entries when requested n_eval is 50. Its thresholds and consecutive-update
rule are unchanged. Per-colour counts, initial carrying/ball positions and loop/timeout labels
are retained in `runs/v2/robust_skills/key_s*_gates.json`.

Training stability is reached, while the independent real-handoff acceptance gate fails. No
candidate is promoted into the canonical library. The planned dependent door, goal and upper-node
training is held at this gate. Further candidate changes require a new recorded experiment.

## 2. Observation execution correction

The common recognition observer was missing its per-action Executor counter update. Goal
termination still worked, while timeout-based closures could not advance. The observer now
calls `observe_reward(0)` after each action. A regression test checks the primitive timeout.

Affected preliminary runs under `plan_replay_*` are superseded. The final GRU data is
`data/gru/development_plan_v2`, its manifest carries observation execution version 2, and the
final runs are `runs/v2/gru/plan2_replay_*`. AE data was also recollected under the corrected
observer. New checkpoints reject incompatible explicitly versioned observer execution and
pin the observer's identity and weight hash. Historical checkpoints without the new field
retain the legacy loading path.

## 3. GRU replay, calibration and continuous routing

The three task stages are Unlock, then DoorKey, then UnlockPickup. Each task has 500 collection
episodes with a grouped 70/15/15 seed split. Old-task replay has full/100/25 episode quotas.
The sampler draws the full baseline's number of windows in every arm, for 30 epochs. Actual
optimizer update counts were checked equal at every stage for every seed.

Temperature fitting and threshold selection use disjoint validation seed groups. Thresholds
are selected from 0.50–0.95 in 0.05 steps, maximising coverage under accepted-prediction error
at most 0.05. All test episodes are outside these groups. Calibration records include coverage,
error, ECE and the selected temperature/threshold.

| Replay arm | Calibrated Unlock identity | DoorKey identity | UnlockPickup identity |
|---|---|---|---|
| Full | 0.97–0.99 | 1.00 | 0.96–0.99 |
| 100 old episodes/task | 0.64–0.90 | 0.99–1.00 | 0.69–0.95 |
| 25 old episodes/task | 0.30–0.54 | 0.99–1.00 | 0.55–0.77 |

Each row range covers training seeds 42–44, with 100 shared fresh seeds per task. The bounded
arms fail the requested retention/new-task criteria. The live GUI uses the preselected seed-42
full-replay calibrated checkpoint. Replay quotas describe selected training episodes. Raw NPZs
are retained for reproducibility. The current runner releases unused old-training arrays after
selection; peak process RAM was not benchmarked.

The streaming router observes continuously, retains its window across source changes, closes
the previous Executor stack after three confident new-task predictions and starts the observer
after five uncertain predictions. A completed root whose goal no longer holds also restarts
observation. StateView versions and its clock are global to the stream.

The evaluator privately changes source envs every 120 ticks. Terminal source scenes are held
until the scheduled change, without calling Gym step after termination. The classifier receives
observations without task-boundary notifications. This protocol includes terminal-scene views
outside the original recognition-only collection distribution.

Final `stream_v2.json` full-replay stable-segment identity is 0.474 / 0.523 / 0.565, with p95
recognition latency 41.75 / 120 / 30.05 ticks. None passes both required criteria. Bounded
replay also fails. The initial controller's `stream.json` records remain available. Continuous
routing remains gated. The GUI uses episode execution.

## 4. AE and lifecycle

Both AE strategies use known-only training and fixed mean+2*sample-std thresholds. Models
are fit on a separate collection with seed range 169000–169499. Original/blue/near-ball/far-ball
tests use fresh seeds 126000–126099 for each task. Scores are the episode mean of the minimum
per-known-task normalised reconstruction error across decision observations.

With original scenes, withholding DoorKey gives AUC 0.992–0.998. Withholding Unlock gives
shared-AE AUC 0.530 and per-task-AE AUC 0.060–0.177, with novel-task recall 0.06. Ball scenes
produce high known-task false alarms. The joint gate over all folds, variants and seeds fails
for both strategies. `runs/v2/ae_plan_gate.json` therefore disables automatic triggering.

`NoveltyDetector` loads frozen AE parameters and feeds persistent novelty to `NoveltyTrigger`.
A real-model smoke test with ball observations verified that failed evidence cannot create a
task root. Five persistent signals can enter lifecycle training only when the gate is accepted.
The classifier/lifecycle target is supplied through `TaskSpec.goal`.

`SkillLifecycle` uses the existing trainers and NodeRegistry, with a SQLite task-root map and
atomic checkpoint-directory publication. Registered roots load with dependency-hash checks.
Duplicate notifications reuse published roots or report an active run. A heartbeat identifies
interrupted training. A checkpoint published before a task-map write failure is reconciled on
the next call without another training attempt. Expired incomplete training is recorded as an
error. Exact optimizer resume is outside this lifecycle protocol.

The real growth-order pilot reconstructs the pre-DoorKey library snapshot containing get_key,
open_door, go_to_goal and unlock_door. It excludes already learned later curriculum roots.

| Training seed | Composite-first decisions / own env steps | Primitive-first own env steps | Fresh success, both arms |
|---|---|---|---|
| 42 | 1,024 / 33,741 | 480,000 | 100/100 |
| 43 | 1,536 / 44,600 | 300,000 | 100/100 |
| 44 | 1,536 / 46,945 | 300,000 | 100/100 |

Candidate budgets are 40,960 decisions and 600,000 primitive steps. The shared library's
pretraining cost is additional to this table. The experiment validates manual declaration,
training, freezing, persistence, duplicate reuse and growth-order selection on DoorKey.
AE-driven autonomous curriculum growth remains gated by novelty performance.

## 5. Cost accounting and dependent experiments

`InteractionCounter` records physical env interactions below reset hooks, so teacher/handoff
preparation is counted. Training and evaluation reports include physical counters. Evaluation
wall time is also recorded for subsequent runs. Historical reports with missing counters retain
unknown exact totals and their known learning-step lower bounds.

`scripts/summarize_cost_ledger.py` deduplicates dependency attempts by run id, adds stopping,
heldout and supplied extra-evaluation interactions, preserves censoring, and computes a
25-percent trimmed mean with a bootstrap interval. `growth_own_costs.json` is a three-seed own-cost
pilot over the newly trained candidates. It does not establish curriculum amortisation.

T9a/T9b, new dependent skill training and the five-seed flat/hierarchy cost comparison remain
gated by the failed key library. Reserved final evaluation also waits for decision 0015 and
locked candidates. No reserved final episode was run.

## Verification and reproduction

- Full test suite, checkpoint dependency/corruption tests, concurrent duplicate notifications,
  publication recovery, replay partitioning, calibration round trip, uncertainty/switch stack
  interruption and physical reset-interaction accounting.
- Final full-suite verification completed with 358 passing tests.
- Frozen registry re-evaluation reproduced all 11 stored scores in an isolated temporary copy.
  The result is `runs/v2/development_regression.json`.
- Streamlit AppTest loaded the calibrated checkpoint and ran Unlock, DoorKey and UnlockPickup.
- Individual logs and report-generation scratch code are under `output/overnight/`.

Run commands inside ens491 with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1. The executable
entry points are `scripts.train_robust_skills`, `scripts.eval_robust_skills`,
`scripts.run_gru_incremental`, `scripts.calibrate_gru`, `scripts.eval_gru_stream`,
`scripts.eval_ae_novelty`, `scripts.run_growth_pilot` and `scripts.summarize_cost_ledger`.
Every measured run retains its parameters or manifests alongside its results. Output paths
for a new experiment must identify a new run. Growth pilot reruns reconcile existing roots.

The current capped entry points round requested budgets down to complete PPO rollouts. The measured
key and growth candidates stopped before those caps. Failed candidate and reset-maker policies
are packaged under runs/v2/robust_skills with file checksums, so they can be loaded independently
of the ignored training archive. Test coverage includes that portable loading path.

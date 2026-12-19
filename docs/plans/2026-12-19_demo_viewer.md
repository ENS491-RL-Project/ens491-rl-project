# Recorded-run demo viewer (2026-12-19)

Evaluation only: nothing is trained, no frozen checkpoint changes, final test seeds untouched. (The live mode below trains one composite at runtime, in a temp folder.)

## What it shows
`demo/viewer/index.html` replays recorded episodes frame by frame: the grid, the phase (observing /
selecting / executing), the GRU's class probabilities while it decides, the executor's active stack
and the action. Four scenes, each with a what-you-see / claim / caveat box. It loads `data.js` with a
plain `<script src>`, so it opens by double-click, with no server.

## Regenerate
```bash
python scripts/record_demo.py        # writes demo/viewer/data.js, ~15 s on CPU
# then open demo/viewer/index.html
python scripts/eval_scaling_probe.py # writes runs/v2/scaling_probe_doorkey.json (scene 4 numbers)
```

## Seeds and checkpoints
- Routed system and flat arms: development layouts 210000–210002 (W4(b)/W8 block). GRU
  `runs/v2/gru/plan2_replay_full_s42/stage3/calibrated.pt`; flat PPO W4(b) seed 42,
  `runs/v2/baselines/w4b_s42/stage2_doorkey.pt` and `stage3_unlockpickup.pt`.
- Supplied-root episodes: layout 210000 on DoorKey-6x6, UnlockPickup, BlockedUnlockPickup,
  DoorKey-8x8, DoorKey-16x16.
- Scaling probe: frozen `solve_doorkey`, deterministic, root supplied, layouts 212000–212049.

## Scenes (claims and caveats as in `index.html`)
| Scene | Claim | Caveat |
|---|---|---|
| 1 Full system | The agent identifies a known task from what it sees and runs the right frozen skill hierarchy. | Recognition waits until the shared observer (`unlock_door`) has opened the door; in Unlock the observer itself finishes the task before the root is chosen. |
| 2 Full depth | Composites reuse frozen skills as options: `solve_doorkey` runs `unlock_door`, which runs `get_key` and `open_door`, then `go_to_goal`. | Which lower skills a composite may use was declared by us (assumption A2). The learned choice beats a random choice among available skills (UnlockPickup: 486/500 vs 359–375/500 fresh episodes, about 4.6× fewer steps); only under a stricter mask that also checks each skill's start condition does random choice tie it. |
| 3 Retention | Old tasks are retained in our system after a task is added; the flat network loses DoorKey and Unlock (3 seeds, 100 layouts each). | Our skills cannot forget by construction (frozen weights), and the classifier is retrained with full replay ([0022](../kb/decisions/0022-recognition-uses-replay.md)). The flat loss is a collapse while training on a task it did not learn within its budget, not a fair continual-learning baseline. |
| 4 Where it fails | DoorKey with the same skills: 6x6 50/50, 8x8 18/50, 16x16 3/50. BlockedUnlockPickup: `open_door` cannot get through the ball; no skill moves it. | Single recorded episodes are examples; the probe is the measurement. Causes on big maps not separated (timeouts tuned to 6x6 vs navigation). With the ball moved, `get_key` also failed near it (W2). |

## Reproduction (2026-12-19, Windows, CPU)
Every episode outcome and the scaling probe matched the advisor's run; pytest 368 passed;
`eval_regression.py` PASSED. `data.js` size differs by PNG encoding only: 8,285,484 bytes here
(Pillow 12.3.0 / zlib 1.3.2) vs 8,342,331 (advisor, Pillow 13.0.0 / zlib-ng 1.3.1); 5121 frames,
content `1df40a69ef3e83153d9784aa3d487b1e673845f7961a8f1ed7f58170458acc81`, pixels
`54c627c7d375b367f4fe91b72b1675c63b76b32d6ab74f4da5e41d37f19807ea` identical on both.

## Live mode (2026-12-20)
```bash
python scripts/demo_server.py        # then open http://localhost:8000 (Ctrl+C stops it)
```
`scripts/demo_server.py` (stdlib `http.server`, no new dependency) serves `demo/viewer/` and a JSON
API: `GET /api/ping`, `GET /api/run?arm=system|flat|added&task=…&seed=…` (plays one episode now with
the code of `record_demo.py`), `POST /api/add_task` (declares DoorKey from its subgoals and trains its
top-level skill over the four frozen skills with `SkillLifecycle(...).run(spec, children,
"composite_first")`, as `run_growth_pilot.py` does). Scenes 5 and 6 appear only when the page is
opened from the server; opened by double-click, the viewer is the recorded viewer above.

| Scene | Claim | Caveat |
|---|---|---|
| 5 Live | The recorded scenes are not hand-picked: you choose the layout, and the whole system runs on it, end to end. | Layouts of the final test set are refused. On development layouts our system missed the goal in 2 of 100 Unlock, 0 of 100 DoorKey and 2 to 6 of 100 UnlockPickup episodes, so a failure here can happen. |
| 6 Add a task | Subgoals and the skills it may use come from us (assumption A1, A2); with those parts in the library, the new skill is trained and accepted in under a minute on a laptop CPU, acceptance check included. | DoorKey is already a known task, so this shows the cost of adding a task, not transfer to an unfamiliar one. The four frozen skills it uses cost 611,817 environment steps beforehand. |

- **Final-test guard:** seeds of `docs/protocols/final_test_v1.json` (and seeds outside
  0…2³¹−1) are refused with HTTP 400; the viewer shows the message.
- **Nothing written to `runs/`:** the live registry and the training archive (`ENS491_RUNS_ROOT`)
  live in a temp folder that is removed when the server stops.
- **Measured (2026-12-20, Windows, CPU):** scene 5, UnlockPickup layout 312345: our system reaches
  the goal in 24 steps, flat PPO does not (288 steps); a final-test seed is refused. Scene 6: accepted
  every time, held-out 50/50, 44,767–46,574 own environment steps; wall time including the
  acceptance check, this laptop: 32–48 s (4 runs; advisor's laptop 12.5–16 s). Playing the added
  skill shows `live_doorkey_composite > unlock_door > get_key / open_door`, then `> go_to_goal`.
  File count under `runs/` unchanged by training; temp folder gone after Ctrl+C; pytest 368 passed.

Walkthrough for presenting: Emir's demo guide (kept outside the repo).

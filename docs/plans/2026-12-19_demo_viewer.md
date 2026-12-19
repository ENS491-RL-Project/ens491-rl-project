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

## Scenes (questions, claims and caveats as in `index.html`)
Rewritten 2026-12-20 in plain language for viewers who do not know the project: each scene states the
question it answers, no experiment codes, and a glossary at the bottom of the page defines layout,
skill, frozen, stack, task classifier, flat PPO and steps. Flat PPO panes are titled by what the network
had learned ("just after learning DoorKey", "after then training on UnlockPickup"), not by stage number.

| Scene | Question | Claim | Caveat |
|---|---|---|---|
| 1 Full system | Can the agent tell which task it is in, and solve it, without being told? | The agent recognises a known task from what it sees and runs the right set of frozen skills. | Recognition happens only after the door is open, because before that the three tasks look alike. In Unlock, opening the door already finishes the task, so the task's own skill is never needed. |
| 2 Full depth | Are skills really built out of earlier skills, several levels deep? | Skills are reused as building blocks: solve_doorkey calls unlock_door, which calls get_key and then open_door; then solve_doorkey calls go_to_goal. Three levels, all frozen. | We chose which lower skills each skill may call; the agent learns only when to call which. Its learned choices beat random choices (UnlockPickup: 486 of 500 episodes vs 359–375 of 500, with about 4.6× fewer steps). Under a stricter rule that offers only skills whose starting condition holds, random choice does as well. |
| 3 Retention | When a new task is learned, are the old ones forgotten? | Our agent still solves old tasks after new ones are added. The flat network forgets: after training on UnlockPickup it loses DoorKey and Unlock (measured on 3 training runs, 100 layouts each). | Our skills cannot forget by design (their weights are frozen), and the task classifier is retrained on stored data from all tasks. The flat network never managed to learn UnlockPickup in its training budget and forgot the old tasks during that failed training, so this is not a fair comparison with methods built to prevent forgetting. |
| 4 Where it fails | Where does it stop working? | We know the limits. DoorKey on 6x6: 50 of 50 episodes; 8x8: 18 of 50; 16x16: 3 of 50. With the ball in front of the door, open_door cannot get through and runs out of time; no skill in the library can move the ball. | Each recorded episode is one example; the counts above are the measurement. We have not separated why big rooms fail (time limits set for 6x6, or finding the way). In earlier experiments where the ball was moved aside, get_key also failed when the ball was near it. |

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

| Scene | Question | Claim | Caveat |
|---|---|---|---|
| 5 Live | Were the recorded episodes picked to look good? | The recorded scenes are not hand-picked: on a layout you choose, the whole system runs end to end. | Layouts kept for our final test are refused, so they stay unseen. On the layouts we used during development our agent missed the goal in 2 of 100 Unlock, 0 of 100 DoorKey and 2 to 6 of 100 UnlockPickup episodes, so a failure here can happen. |
| 6 Add a task | Once the building blocks exist, how much does it cost to add a task? | With the building blocks in place, the new skill is learned and passes its test in under a minute on a laptop CPU. We supply the goal and the list of usable skills; the agent learns when to use each. | DoorKey is a task the library already knows, so this shows the cost of adding a task, not of learning a truly unfamiliar one. The four skills it reuses cost 611,817 environment steps to learn beforehand. |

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

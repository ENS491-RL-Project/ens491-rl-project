### 2.3.4 The Choice Task: No Choice Learned

In a task built so that the right skill depends on what the agent sees, no selector learned to make that
choice, and the cause lies in the task, not in the selector's network.

We built this task because the curriculum tasks cannot show whether a selector has learned anything.
On them, a mask that allows only the next sub-goal in the fixed order lets a random selector succeed as
often as the learned one (Section 2.3.3). The choice task is a DoorKey variant with a yellow and a blue
key, a door whose colour changes from episode to episode, and one key-fetching skill per colour. At the
first decision both key skills are allowed, and only the one matching the door is right.

No run reached the acceptance level (Table X). We trained three seeds under each of two masks for 100
policy updates each. Under the goal-only mask (any skill whose goal is not yet reached may be chosen),
the best run succeeded in 40 of 50 test episodes; under the strict mask (only the next skill in the task's
order may be chosen), the best succeeded in 33 of 50 (deterministic in both cases).

Table X. No choice-task run reached 90 % success. Held-out test episodes, deterministic, three seeds per
mask.

| Mask | Runs | Held-out success (range over seeds) | Accepted |
|---|---|---|---|
| Goal-only | 3 | 39/50 – 40/50 (0.78–0.80) | 0 of 3 |
| Strict | 3 | 24/50 – 33/50 (0.48–0.66) | 0 of 3 |

More exploration did not help either. We added four strict-mask runs: one repeat of an earlier run with
unchanged settings, which reproduced that run exactly, and three with a higher entropy coefficient
(0.05 instead of 0.01), a setting that pushes the policy to try more varied choices. Across the six
distinct strict-mask runs, the selector picked the key that matches the door first in at most 72 % of
episodes. In three runs the first key depended on the door's colour only weakly (Fisher's exact test,
p = 0.004 at the original setting and p = 0.021 twice at the higher entropy, not corrected for testing
several runs).

The selector's network can read the door's colour. Trained with supervision, that is, given the correct
key as a label, the same network predicts it with 94.0 % accuracy from 1,000 examples and 99.7 % from
4,000. The failure is therefore not one of what the network can represent.

The task itself was flawed: a wrong pick can be undone. A key skill that starts with the wrong key
drops it and fetches the right one in 43 of 50 episodes. A wrong choice therefore costs only time, and
the training signal for choosing correctly is weak. In its current form the task cannot test whether a
selector chooses by what it sees. A redesign in which a wrong pick cannot be undone is planned
(Section 5).

### 2.3.8 Lateral Connections: No Measurable Forward Transfer

Connecting a new skill to an earlier frozen skill did not make it learn measurably faster. This was
tested on one pair of skills only.

A lateral connection lets a new skill's network read the internal signals of an earlier, frozen network,
as in Progressive Networks; the hope is that the new skill then learns faster (forward transfer).
Progress Report I planned a comparison with and without such connections. We trained the
goal-reaching skill (`go_to_goal`) in three ways, ten training seeds each: with no lateral connection
(arm A), with one from the frozen door-opening skill (arm B), and, as a control, with one from an
untrained network of the same shape (arm C). Every run had a fixed budget of 401,408 environment
steps and was evaluated every 4,096 steps. We measured the steps each run needed to meet the
acceptance rule. The criterion was fixed before the runs: arm B counts as faster only if p < 0.05 and its
median is at most 0.80 of arm A's.

No arm learned faster than another (Table 9). Arm B's median was 98 % of arm A's (ratio 0.977,
p = 0.469), far from the criterion. One arm-B run never met the acceptance rule within the budget; it
is counted at the budget, so its true number of steps is only known to be larger.

The experiment could miss a small effect, but probably not a large one. We estimated its sensitivity
afterwards from the measured spread of arm A: it would have detected a true 25 % reduction in steps
80 % of the time, and a 20 % reduction only 47 % of the time. An effect of 25 % or more is therefore
unlikely, while a smaller one cannot be excluded. We do not claim forward transfer through lateral
connections.

Table 9 also gives each arm's final score on a separate set of 500 test episodes (deterministic). On this
set, 15 of the 30 runs scored below 90 %.

Table 9. Lateral connections did not reduce the steps `go_to_goal` needed to be accepted. Ten seeds per
arm; final score is deterministic, on 500 separate test episodes.

| Arm | Accepted | Median steps to acceptance | Range of steps | Final score, median |
|---|---|---|---|---|
| A: no lateral connection | 10/10 | 190,464 | 143,360 – 221,184 | 0.901 |
| B: lateral from frozen door-opening skill | 9/10 | 178,176 | 155,648 – 401,408 (one run censored at the budget) | 0.875 |
| C: lateral from untrained network | 10/10 | 184,320 | 147,456 – 196,608 | 0.919 |

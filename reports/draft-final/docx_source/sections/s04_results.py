# Section 4. Claims rows in brackets after each paragraph (comments only).

h1("RESULTS & DISCUSSION")
p("Within the reduced scope set in December (Section 2.1), the system runs end to end and each of "
  "the Proposal's objectives has an outcome (Table 3); one, planning, was not attempted, and the "
  "final test is still to run. The "
  "rest of this section gives the three findings (reuse, retention, recognition), then what we "
  "tested and dropped, what worked only in part, and where the system stops, then the demo, "
  "how the results differ from the plan and from related work, and the cost. Every success rate below comes from development layouts and, unless marked otherwise, from deterministic execution "
  "(Sections 3.1 and 3.5); none comes from the reserved final test set, which is still unopened.")

tab("Table 3. The Proposal's objectives and how far they were met.",
    ["Proposal objective", "Final form", "Outcome"],
    [
        ["Continual learning without interference (Progressive Networks)",
         "Frozen skills; the Progressive-Network lateral connection (Section 2.1) was tested",
         "Adding tasks did not break the earlier ones end to end, with skills that are frozen by construction; flat PPO lost one or both in every run (4.2). The lateral connection gave no measurable benefit (4.4)"],
        ["Task detection without labels (autoencoder and GRU)",
         "The GRU picks the top-level skill; the autoencoder is trained but not used by the system",
         "GRU correct in 96–100 % of episodes on the known tasks, after a shared opening (4.3); autoencoder partial, failed its pre-set criterion (4.5)"],
        ["Hierarchical reuse through options chosen by a meta-controller",
         "Higher skills choose among frozen lower skills",
         "Reuse shown: DoorKey at three levels; UnlockPickup 49/50 against 0/50 for flat PPO stopped at its budget of 3,000,320 steps (one effective run on our side, one skill admitted under an exception, hand-written subgoals on our side only); under the default mask the learned choice beats random choice, and it matches the hand-coded order of the strict mask (4.1)"],
        ["Planning over options (stretch goal)", "Not attempted", "Future work (8)"],
        ["A graphical interface for inspecting the agent", "Step-by-step viewer", "Done: four recorded scenes and two live ones (4.7)"],
    ], [2.6, 2.6, 4.4])
# [brief objectives table; U1, U2, U12, K2, N4, P1]

# ------------------------------------------------------------------------------------
h2("4.1 Frozen Skills Are Reused Unchanged in New Tasks")
p("The door-unlocking skill was learned once, on the Unlock task, and then runs unchanged inside "
  "two harder tasks. In DoorKey it is chosen by the DoorKey skill, which adds a skill that walks "
  "to the goal square; in UnlockPickup it is chosen by the UnlockPickup skill, which adds skills "
  "for dropping the key (the agent can carry only one object) and for picking up the box "
  "(Figure 2b). The DoorKey hierarchy is three levels deep "
  "and succeeded in 50 of 50 held-out episodes (deterministic) with each of three separately "
  "trained selectors.")
# [U10, U12]

p("On UnlockPickup the hierarchy succeeded in 49 of 50 held-out episodes, where flat PPO "
  "succeeded in none (both deterministic). Flat PPO, the conventional alternative, is one network "
  "trained with PPO directly on the task's reward (Section 3.5). It was stopped at its budget of "
  "3,000,320 environment steps on each of three training seeds without passing the acceptance "
  "rule, so its training cost is censored: the true cost is unknown and at least that budget. A flat "
  "network with memory (a recurrent policy) also scored 0 of 50 on three seeds after the same "
  "budget. Flat PPO can do better after other tasks: in the sequence of Section 4.2, one of five "
  "flat networks reached 81 of 100 on UnlockPickup, though it lost DoorKey. The "
  "comparison is not like for like: our skills are rewarded for subgoals we wrote and combined in "
  "a structure we declared, while flat PPO receives only the task's own reward, which it gets "
  "only on success; we did not separate how much of the gap comes from reuse and how much from "
  "those written subgoals. Flat PPO was also scored only with deterministic actions; "
  "a deterministic policy can repeat the same action in a loop, and we did not measure flat PPO "
  "with sampled actions.")

p("The 49 of 50 is in effect one result, and it includes one skill that did not pass our "
  "acceptance rule. The three training seeds of the UnlockPickup skill produced selectors that "
  "act identically on every test episode, so they count once. The box-picking skill failed the "
  "acceptance rule and was admitted under an exception, a test we wrote down after that failure "
  "and before using it. We trained the skill ten times; six runs met the test, and we kept the "
  "first. From the states in which its parent hands over control it then succeeded in 485 of 488 "
  "episodes, but on the same layouts that were used to choose it, so this is a selection figure "
  "and not an independent score. From its own training start states it succeeds in 41 of 50 "
  "held-out episodes. Table B5 gives the test and the scores.")
# [U1, U2, U17, U7, U9]

p("The learned choice of the next skill matters under the default mask. Under this mask a skill "
  "may be chosen whenever its goal has not been reached yet (Section 3.2). On 500 fresh layouts, "
  "separate from those used to choose the box-picking skill, "
  "the UnlockPickup skill succeeded in 486 episodes (97 %; Wilson 95 % interval 95–98 %), taking "
  "31 steps on average; choosing "
  "uniformly at random among the available skills succeeded in 359 to 375 of 500 (72–75 %, three "
  "random runs) and took 139 to 148 steps. The lower-level skills acted deterministically in "
  "both. Under the strict mask, which also requires a skill's start condition to hold, only the "
  "next skill in the order the task requires is available, so \"random\" choice there simply "
  "follows that order and ties the learned "
  "selector: 49 of 50 held-out episodes in 29 steps, exactly as the learned selector under the "
  "default mask. The learned selector thus reaches, without being given it, the performance that "
  "the hand-written order of the strict mask provides. When that order is known and written into "
  "the mask, learning adds nothing; it matters when only the goals are declared. DoorKey shows the same pattern (Table 4). A training seed here retrains only the selector; the "
  "frozen children are the same in every run.")
# [U3, U4, U5, X1]

tab("Table 4. Reuse results: the learned selector beats random choice under the default mask and "
    "ties it under the strict mask. Top-level skill given (no recogniser); skills act "
    "deterministically; random selectors choose uniformly; "
    "flat PPO censored at its budget.",
    ["Task and selector", "Layouts", "Successes", "Mean steps (all episodes)"],
    [
        ["DoorKey, learned (3 seeds)", "50 held-out", "50/50 each", "14.2"],
        ["DoorKey, random among available", "50 held-out", "41–46/50", "113–143"],
        ["DoorKey, random, strict mask", "50 held-out", "50/50", "14.2"],
        ["UnlockPickup, learned (3 identical seeds)", "50 held-out", "49/50", "29.0"],
        ["UnlockPickup, learned", "500 fresh", "486/500", "31.1"],
        ["UnlockPickup, random among available", "500 fresh", "359–375/500", "139–148"],
        ["UnlockPickup, random, strict mask", "50 held-out", "49/50", "29.0"],
        ["UnlockPickup, flat PPO (3,000,320 steps per seed)", "50 held-out", "0/50", "—"],
        ["DoorKey added over four frozen skills (3 seeds)", "100 fresh", "100/100 each", "13.4"],
    ], [4.6, 1.6, 1.6, 1.3])
# [X1, U1, U3, U4, U5, U2, G2]

p("Once its parts exist, a new task can be added in seconds; the parts themselves cost far more. "
  "In a separate test we declared "
  "a new DoorKey skill over four frozen skills (the key-fetching, door-opening, go-to-goal and door-unlocking skills) "
  "and trained only its choices. It passed the acceptance rule after 33,741 to 46,945 environment "
  "steps of its own, 8.8 to 14.2 seconds of training on a laptop CPU (three seeds), and succeeded "
  "in 100 of 100 fresh episodes on every seed (deterministic). Training a single new primitive "
  "on the whole DoorKey task instead, which amounts to flat PPO rewarded by our own goal, took 300,000 to 480,000 steps (172 to 279 seconds) for "
  "the same 100 of 100 fresh episodes on each of three seeds. The first figure leaves out the 611,817 steps already spent on the four "
  "frozen skills it reuses, more than the single primitive needed, and the choice of those four "
  "was ours. DoorKey is also a task the library already knew, so this shows the cost of adding, "
  "not transfer to an unfamiliar task. Adding a task is cheap only when the library already exists for other reasons.")
# [G1, G2, G3, G5]

# ------------------------------------------------------------------------------------
h2("4.2 Adding Tasks Does Not Break the Earlier Ones End to End")
p("Adding tasks does not break the earlier ones end to end. After each task was added, our "
  "system and flat PPO were tested on the same 100 layouts per task (deterministic; Figure 3). "
  "Our system, recognition included, succeeded in 98 of 100 Unlock episodes and 100 of 100 "
  "DoorKey episodes at every stage, with each of three separately trained recognisers. The frozen "
  "skills are the same in all three; each flat PPO seed is a fully separate run. This is less surprising than it "
  "may look. The skills cannot forget by construction, because they are frozen. Of the two old "
  "tasks, Unlock is finished by the opening skill before recognition in 98 of 100 episodes, and "
  "DoorKey is easy to recognise (Section 4.3). The comparison with flat PPO, below, is what makes "
  "the result informative.")

p("Retraining the recogniser after each new task cost the old tasks nothing. The recogniser is "
  "the only part that changes between stages, so we compared every old-task result with a run in "
  "which the correct top-level skill is given from the first step, without the shared opening. In all nine comparisons the two agreed "
  "on every episode.")
# [T1, T2, T4, T15, T16, T17]

fig("retention", 6.3,
    "Figure 3. Retention after each task is added, on the same 100 layouts per task. Our system "
    "(solid) stays at 98 (Unlock) and 100 (DoorKey); flat PPO trained on the same sequence "
    "(dashed) ends at 0 on both tasks in two of three seeds. Our skills are frozen, so they cannot "
    "change; the three seeds of our system share them and differ only in the recogniser. All scores "
    "are deterministic.")

p("One flat PPO network trained on the same sequence lost one or both of its earlier tasks in "
  "every run. In two of three "
  "seeds it fell to 0 of 100 on both Unlock and DoorKey after its UnlockPickup stage. The third, "
  "seed 43, ended with Unlock at 91 of 100 and fell from 68 to 0 on DoorKey; its DoorKey stage had ended at "
  "its budget of 1.5 million steps without passing the acceptance rule. "
  "Two further flat training seeds, 45 and 46, also ended at 0 of 100 on both earlier tasks; the "
  "hierarchy and the recogniser were trained on seeds 42 to 44 only.")
# [T5, T6, T8, T10]

p("Table 5 gives the full matrix behind Figure 3, together with the run in which the correct "
  "top-level skill is supplied instead of recognised. Where a flat stage was accepted, "
  "it was accepted on its own stopping layouts, so it can score below 90 on these layouts (88 for Unlock, seed 42). "
  "In seed 43, Unlock fell to 22 while DoorKey was trained and recovered to 91 during the "
  "UnlockPickup stage, in which this seed, unlike the others, found reward (81 of 100 on "
  "UnlockPickup).")
tab("Table 5. Retention: successes per 100 common layouts (210000–210099), training seeds "
    "42 / 43 / 44 (our system: recogniser only; flat PPO: whole network), deterministic.",
    ["After stage", "Task", "Supplied top-level skill", "Our system (recognised)", "Flat PPO"],
    [
        ["1 Unlock", "Unlock", "98 / 98 / 98", "98 / 98 / 98", "88 / 96 / 96"],
        ["2 DoorKey", "Unlock", "98 / 98 / 98", "98 / 98 / 98", "82 / 22 / 75"],
        ["2 DoorKey", "DoorKey", "100 / 100 / 100", "100 / 100 / 100", "100 / 68 / 96"],
        ["3 UnlockPickup", "Unlock", "98 / 98 / 98", "98 / 98 / 98", "0 / 91 / 0"],
        ["3 UnlockPickup", "DoorKey", "100 / 100 / 100", "100 / 100 / 100", "0 / 0 / 0"],
        ["3 UnlockPickup", "UnlockPickup", "98 / 98 / 98", "98 / 98 / 94", "0 / 81 / 0"],
    ], [1.8, 1.6, 2.2, 2.2, 1.8])
# [T1-T7, T10]

p("In four of the five flat seeds, the loss is a collapse while the network trains on a task that "
  "gives it no reward. After 3,000,320 steps on UnlockPickup these four scored 0 of 100 on it, "
  "and 0 on both old tasks. We repeated this stage for one million steps from the accepted DoorKey "
  "weights of the same four seeds, scored on the same 100 layouts. DoorKey fell to 0 of 100 in all "
  "four. With a learning rate ten times smaller DoorKey still fell in all four; the best kept "
  "60 of 100, the others 0.")

p("The remaining seed, 43, shows that plain PPO also loses old tasks while it is learning. It did find "
  "reward on UnlockPickup and reached 81 of 100 there, still below the acceptance rule, but its "
  "DoorKey score fell from 68 to 0. Earlier, its Unlock score had fallen from 96 to 22 while it "
  "trained on DoorKey.")

p("The comparison shows what happens to plain PPO in this sequence, and no more than that. We did "
  "not run a tuned continual-learning baseline, such as weight penalties or replay [5, 6], and we "
  "did not measure whether sampled actions would do better.")
# [T9, T13, T14, T7]

# ------------------------------------------------------------------------------------
h2("4.3 The Recogniser Identifies the Known Task After a Shared Opening")
p("The recogniser identifies which known task is running in 96 to 100 % of episodes, and on the "
  "tasks where its choice matters it is correct in 97 to 100 %. After all "
  "three tasks had been added, and the recogniser retrained with replay after each, it chose the "
  "correct top-level skill in 96 to 99 of 100 Unlock episodes, 100 of 100 DoorKey episodes and 97 "
  "to 100 of 100 UnlockPickup episodes across three training seeds, on the layouts of Figure 3. "
  "On Unlock and DoorKey the resulting task success equalled that obtained when the correct "
  "skill is given; on UnlockPickup it was 98, 98 and 94 of 100 against 98 (Table 5). Of the "
  "four extra failures behind that 94, three were wrong choices; in one the right skill failed "
  "from where the opening had left the agent. Its choice "
  "matters for DoorKey and UnlockPickup. In Unlock the decision is still counted, but it comes "
  "after the task is done; and DoorKey can be recognised even without the opening (below), so "
  "the hard case is telling UnlockPickup from Unlock.")
# [K2, T4]

p("It does so only after the shared opening. The recogniser decides when the door-unlocking skill "
  "has finished. How long that takes depends on where the key and door are: on average about 9 "
  "steps in DoorKey (4 to 19; the episode of Figure 4 took 18) and about 19 in Unlock and "
  "UnlockPickup, whose layouts are two rooms wide (Figure 1). In Unlock that opening already completes the task in 98 of 100 episodes, so "
  "there the episode ends as the door opens; the recogniser still makes its choice on that last "
  "observation, which is scored but changes nothing. The recogniser also relies on replay: after "
  "each new task it is retrained on stored observations from episodes of all earlier tasks. The "
  "Proposal excluded replay; we use it only in the recogniser, while the skills use none "
  "(assumption A7).")
# [X2, T16, K8]

p("Without the shared opening, Unlock and UnlockPickup cannot be told apart from the first "
  "observations. In a scripted control in which the agent only turned in place at the start of an episode, the recogniser "
  "identified Unlock in 0 to 41 % and UnlockPickup in 3 to 21 % of episodes (range over three "
  "training seeds, 100 episodes per "
  "task; DoorKey stayed at 100 %), because some starts of the two tasks look identical from where the agent stands. "
  "The recogniser in this control was trained on the same kind of turning episodes.")
# [K5, X8]

p("Recognition is decided once per episode. Detecting a change of task in the middle of an "
  "episode was implemented, but in a test stream in which the task changed every 120 steps it "
  "named the running task correctly in only 47 to 57 % of the steps (one test stream per training "
  "seed); it stays switched off "
  "(assumption A3).")
# [K9]

p("The viewer's temperature-scaled copy of the recogniser (Section 3.4) was checked on 100 fresh "
  "layouts per task, different from those of Table 5, for each of the three training seeds. It "
  "chose the correct task in 97 of 100 Unlock episodes on each seed, 100 of 100 DoorKey and 99 to "
  "100 of 100 UnlockPickup, and the system with it succeeded in 98, 100 and 97 to 98 of 100 "
  "episodes (deterministic), against 98, 100 and 98 with the correct top-level skill given on "
  "the same layouts.")
# [K12, K13]

# ------------------------------------------------------------------------------------
h2("4.4 What We Tested and Dropped: the Progressive-Network Connection")
p("A Progressive-Network lateral connection gave no measurable speed-up, so the final design does "
  "without it. In Progressive Networks [7] a new network also reads the hidden layers of earlier, "
  "frozen networks through learned lateral connections, so that it can reuse their features. We "
  "trained the go-to-goal skill ten times in each of three ways: with no lateral connection, with "
  "one from the frozen door-opening skill, and with one from an untrained network of the same shape, "
  "a control for the extra parameters. The median number of environment steps needed to pass the "
  "acceptance rule was 190,464, 178,176 and 184,320 respectively; one run with the lateral "
  "connection never passed within its budget of 401,408 steps and is counted at that budget.")
# [P1]

p("The difference is not significant, and a reduction of a quarter would probably have been detected. "
  "A one-sided "
  "Wilcoxon signed-rank test [21] on the paired training seeds found no advantage of "
  "the lateral connection over none (p = 0.47) or over the untrained control (p = 0.35). The rule "
  "fixed in advance also required the median of the paired ratios of steps to be 0.80 or less; it "
  "was 0.98. A simulation based on the spread of the runs without a lateral connection shows "
  "that the test would have detected a true reduction of 25 % about 8 times in "
  "10, so smaller effects are not excluded. The result covers one pair of skills and one measure.")
# [P2, P3]

# ------------------------------------------------------------------------------------
h2("4.5 Partial Result: the Autoencoder Flags What Looks New, Not Every New Task")
p("The autoencoder flagged scenes that look new, but it did not flag Unlock, whose scenes all "
  "occur in the known tasks. An autoencoder [8, 9] is a network trained to reproduce its input; a high "
  "reconstruction error, here averaged over an episode to give one score, suggests observations unlike the training data. We trained it on two "
  "known tasks and tested whether it flags the third, held out, as new, with a threshold fixed on "
  "known data (mean plus two standard deviations of the score), using two variants: one shared "
  "autoencoder, and one per known task. We report the area under the receiver operating "
  "characteristic (ROC) curve, the AUC: 1.0 means the score separates new from known episodes "
  "perfectly, 0.5 means chance. Each test used 100 episodes per task and three training seeds. "
  "With DoorKey held out the AUC was 0.99 (0.992–0.998 over seeds and variants), and with "
  "UnlockPickup held out 0.97.")
# [N1, N3]

p("Novelty detection failed when Unlock was held out, the one task whose scenes all occur in the "
  "other two. The AUC was 0.06 to 0.18 for one autoencoder per known task and 0.53 for one shared "
  "autoencoder, and only 6 % of the new-task episodes were flagged, in every seed and both "
  "variants. An AUC well below "
  "0.5 means that Unlock looked more familiar than the known tasks; that its scenes are contained "
  "in the other tasks is the most likely reason, which we did not test separately. In test "
  "variants that place a ball near or far from the agent, an object none of the three known tasks "
  "contains, known-task episodes were flagged as new in 53 to 95 % of cases; since a ball does "
  "make the scene new, these flags may be partly correct (100 episodes per "
  "task; range over the two ball positions, the held-out task, seeds and variants). The criterion fixed in advance (AUC at least "
  "0.90, at most 5 % false alarms and at least 80 % of new-task episodes flagged, in every case) "
  "was not met, so the novelty score is left unused; a new task is announced by the "
  "user (assumption A4).")
# [N2, N6, N5, N4]

# ------------------------------------------------------------------------------------
h2("4.6 Where the System Stops")
p("Reuse fails when there is a ball in the room. In BlockedUnlockPickup a ball stands in front of "
  "the door and must be moved first, and all our skills were trained without a loose ball. We "
  "first let a script move the ball to another cell of the same room before the episode, so that "
  "it no longer blocked the door, and ran the UnlockPickup skill with the top-level skill given. "
  "It succeeded in 132 of 500 episodes, against 483 of 500 on the same 500 layouts with the ball "
  "deleted (deterministic). Most failures began with the first skill in the sequence: with the "
  "ball still in the room, the key-fetching skill reached its goal in only 201 of the 500 episodes.")

p("Our attempts to repair this did not succeed. We trained a skill that moves the ball; it "
  "succeeded in 480 to 493 of 500 episodes on a second set of 500 layouts (three training seeds, "
  "deterministic). The frozen skills still failed after it. We then tried two versions of this "
  "skill that leave the ball further from the agent, and two key-fetching skills trained with a "
  "ball present. The bar fixed in advance was that the frozen skills succeed in 90 % of the "
  "episodes that follow the ball-moving skill. None of the four attempts reached it; the best "
  "UnlockPickup result was 162 of 500 on that second set. Flat PPO also scored 0 of 50 held-out episodes on this task, on each of three training "
  "seeds, after 3,000,320 steps. A repair would need ball-aware versions of several skills, which we did not build.")
# [B1, X9, B3, B4]

p("The same skills succeed far less often in bigger rooms. We ran the frozen DoorKey skill, with "
  "the top-level skill given, in DoorKey rooms larger than the 6x6 rooms it was trained in: it "
  "succeeded in 50 of 50 episodes at 6x6, 18 of 50 at 8x8 and 3 of 50 at 16x16 (deterministic). "
  "Most failures happened while the go-to-goal or the key-fetching skill was active (22 and 7 of "
  "the 32 failures at 8x8; 17 and 29 of the 47 at 16x16). We did not separate the two likely "
  "causes: time limits set for 6x6 rooms, and navigation that does not carry over to larger "
  "rooms.")

p("A choice that depends on colour was not learned. In a variant of Unlock with two keys, where "
  "the agent must fetch the key whose colour matches the door, the selector choosing between the "
  "two key-fetching skills did not pass the acceptance rule; it scored 39, 40 and 40 of 50 "
  "held-out episodes on three training seeds (deterministic). The three skills built for this "
  "task are frozen but unused (Appendix B).")
# [S1, S2, S3]

# ------------------------------------------------------------------------------------
h2("4.7 The Demo: Recorded and Live Runs")
p("A step-by-step viewer makes each run of the system inspectable: at each step it shows the "
  "grid, the stack of active skills, the recogniser's probability for each task, and whether the "
  "recogniser is still watching or the task's own skill is running (Figure 4). A timeline under "
  "the episode colours every step by the skill that moved the agent. The viewer calls the "
  "recogniser the task classifier and names skills by their code names: get_key, open_door, "
  "go_to_goal and unlock_door are the key-fetching, door-opening, go-to-goal and door-unlocking "
  "skills. Four scenes replay recorded episodes: the full system, a three-level hierarchy, "
  "retention against flat PPO, and the failures of Section 4.6; each states the question it "
  "answers, our claim and its caveat.")

p("Figure 4 shows one recorded DoorKey episode, which also illustrates the whole method. It is "
  "on the first of the 100 common layouts of Table 5, not a chosen one, and its opening is longer "
  "than average (Section 4.3). For its "
  "first 18 steps the shared opening runs: the door-unlocking skill first chooses its "
  "key-fetching child, which reaches the key and picks it up at step 11, then its door-opening "
  "child, which walks to the door and opens it at step 18. The probability that the viewer's "
  "recogniser (the temperature-scaled copy) gives "
  "DoorKey is above 90 % from the third step on, but it decides only once the opening has "
  "finished. It then starts the DoorKey skill, whose first choice is the go-to-goal skill; that "
  "skill reaches the goal square in six more steps, 24 in all. Nowhere in the episode is the "
  "task's name given to the agent.")

p("Two live scenes run the same system on layouts chosen while the viewer runs; they "
  "illustrate the measured results but add no evidence of their own. In the first, our agent "
  "and the flat PPO network of training seed 42, after its training on all three tasks "
  "in turn, play the same layout, which shows on one layout the collapse that Table 5 measures "
  "over 100. In the second, DoorKey is added over the four frozen skills of Section 4.1 and its "
  "new top-level skill is trained, checked with the acceptance rule and played on a new layout, "
  "as in that section's test. Both scenes refuse layouts of the reserved final test set, so that "
  "set stays unseen.")
# [D1, D4, D5, T5]

fig("viewer", 5.2,
    "Figure 4. The viewer at step 14 of a recorded DoorKey episode, with the temperature-scaled "
    "recogniser: the shared opening is running and the recogniser already gives DoorKey 100 % "
    "(rounded). In the timeline, hatching marks the steps before the task was recognised.")

# ------------------------------------------------------------------------------------
h2("4.8 How the Results Differ From the Plan and From Related Work")
p("The results differ from the Proposal's plan in three ways. Retention comes from freezing whole "
  "skills, not from Progressive-Network columns; the lateral connection, the Proposal's means of "
  "transfer between columns, was tested and dropped (Section 4.4). Recognition needs an action, "
  "the shared opening, before it can tell Unlock from UnlockPickup; the Proposal planned to identify tasks from "
  "observation sequences alone. And the library does not grow by itself: every skill and its "
  "children are declared by hand, whereas the Proposal aimed at an agent that detects a new task "
  "and adds skills for it. The first difference began with the October redesign (Section 7.2), and "
  "the later test of the lateral connection gave no reason to go back; the second came from a "
  "measurement; the third from the reduction of scope.")

p("Relative to related work, the contribution is the combination, measured in one running "
  "system. Progressive Networks [7], CompoNet [14] and the Hierarchical Orchestra of Policies [15] "
  "freeze earlier policies and reuse them for new tasks, but their reusable units are the "
  "policies of whole earlier tasks; option methods [11, 16] and task hierarchies such as MAXQ [24] "
  "compose skills, but within one task. "
  "In our library a composition is itself a frozen skill that a later task can choose: DoorKey and "
  "UnlockPickup both choose the door-unlocking skill, a composite, exactly as they choose a "
  "primitive. Retention and recognition are measured with this library in the loop, on the same "
  "layouts as a flat baseline. The evidence covers one task family and a structure declared by "
  "hand, so we present it as a working example, not as a general method.")

# ------------------------------------------------------------------------------------
h2("4.9 Cost, Carbon Footprint and Economic Feasibility")
p("Reuse has not yet made training clearly cheaper overall. We measure cost in environment steps of training. On UnlockPickup the new skills "
  "cost about 2.38 million steps per run, counting the failed runs to be expected for the "
  "box-picking skill (2.79 million with the reused door-unlocking skill), "
  "while flat PPO spent 3.0 million steps per run without passing the acceptance rule. Flat PPO "
  "therefore costs at least 1.26 times as much as the new skills, or at least 1.07 times as much "
  "counting the reused skill; both are lower bounds only because flat PPO's cost is censored. Through Unlock and DoorKey "
  "together there is no advantage: the hierarchy cost 0.56 to 0.77 million steps and flat PPO 0.65 to 0.90 "
  "million (one separate network per task, three training seeds). The 2.38 million is the cost of building the UnlockPickup skills again, knowing how; "
  "finding out how to train the box-picking skill cost about 28.5 million steps, which this "
  "comparison leaves out. A matched "
  "comparison over five seeds was not run (Appendix C).")
# [C1, C2, C3, C5, C6]

p("Energy was not measured, so the carbon footprint is an estimate. We use the same assumed "
  "figures as our previous progress report, 90 W per running process and 0.4 kg CO₂ per kWh. The "
  "training runs with a recorded duration add up to about 36 process-hours (hours of one running "
  "training process each) on "
  "laptop CPUs. Recogniser training and evaluation runs are not counted, which makes the estimate "
  "too low; several processes often shared one machine, so 90 W for each makes it too high. At 90 W per process "
  "this is about 3.3 kWh, or about 1.3 kg of carbon-dioxide equivalent (CO₂e), a rough figure. The "
  "Proposal had estimated 1.5–4.5 kWh for one full training run on a GPU; our figure covers all "
  "recorded runs on CPUs. The course template asks for the footprint per functional "
  "unit, the unit of service being compared; ours is adding one task to the library. The DoorKey "
  "skill built over frozen skills needed 9 to 14 seconds of training (about 0.2–0.4 Wh, under "
  "0.2 g CO₂e), against 172 to 279 seconds (about 4–7 Wh, 1.7–2.8 g) for a single new primitive "
  "on the whole task, but only because the frozen skills already existed (Section 4.1). "
  "Economically, the system needs no purchase: it runs on existing laptops with open-source "
  "software and has no supply chain. Its circular element is reuse: a trained skill is used "
  "again by later tasks instead of being retrained.")
# [E3, E4, E5, G1, G3]

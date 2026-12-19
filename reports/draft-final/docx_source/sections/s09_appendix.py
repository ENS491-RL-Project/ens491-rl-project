# Section 9: appendix. Claims rows in brackets (comments only).

h1("APPENDIX")
p("The appendix holds the design decisions, detailed result tables, training settings, the cost "
  "arithmetic and a glossary. Every number in the report is traced to its result file in a claims "
  "table kept with the report source in the project repository (`reports/draft-final/claims.md`, "
  "read at commit `bb240b9`).")

# ------------------------------------------------------------------------------------
h2("A. Design Decisions")
p("Design choices were recorded as numbered decisions. Table A1 lists them with the rule each "
  "introduced; the body of the report states the rules without their numbers.")
tab("Table A1. Design decisions and their status on 19 December 2026.",
    ["No.", "Rule", "Status"],
    [
        ["0001", "Replace the first design (Progressive-Network columns and a meta-controller) with skill nodes", "Accepted"],
        ["0002", "Skills form a graph: a skill may have several parents", "Accepted"],
        ["0003", "Progressive Networks tested off the critical path, not dropped in advance", "Accepted"],
        ["0004", "The acceptance rule (Section 3.1)", "Accepted"],
        ["0005", "Tasks declared by hand, in a fixed bottom-up order", "Accepted (first phase only)"],
        ["0006", "The claim: compose skills, reuse compositions, keep old tasks", "Accepted as the direction"],
        ["0007", "Automatic growth of the library in scope", "Superseded by 0021"],
        ["0008", "A shared code map for the team, built locally", "Accepted"],
        ["0009", "The cap on choices is counted per composite skill", "Accepted"],
        ["0010", "Design questions are settled by experiment", "Accepted"],
        ["0011", "Box-picking skill: half of training starts from the parent's hand-over states", "Accepted"],
        ["0012", "Number reserved; not written", "—"],
        ["0013", "Lateral test: source is the frozen open-door skill, with an untrained control", "Accepted"],
        ["0014", "A skill that never met the acceptance rule may be frozen on a test fixed in advance, for one named parent", "Accepted"],
        ["0015", "Final test set: reserved layouts, opened once per finished system", "Accepted"],
        ["0016", "A parent records its children's weight fingerprints; a mismatch on loading is an error", "Accepted"],
        ["0017", "Reusing the skills with a ball in the room", "Closed: no option passed"],
        ["0018", "Recogniser labels are the top-level tasks; shared opening; decision at episode start", "Accepted"],
        ["0019", "Autoencoder threshold fixed in advance; automatic triggering off", "Accepted"],
        ["0020", "How the end of a skill is signalled to training", "Accepted"],
        ["0021", "Scope reduced to a working, demonstrable system", "Accepted"],
        ["0022", "Replay in the recogniser only; none in the skills", "Accepted"],
    ], [0.8, 6.6, 2.4])
# [docs/kb/decisions/*.md Status lines, read 2026-12-19]

# ------------------------------------------------------------------------------------
h2("B. Detailed Results")
p("Table B1 lists the eleven frozen skills with their held-out scores. Eight of them form the "
  "hierarchies of Figure 1; the other three were built for a task in which the agent must choose "
  "the key whose colour matches the door, whose selector did not pass the acceptance rule. Two "
  "scores are below 90 %. The blue-key skill passed the acceptance rule on its stopping layouts "
  "but scores 43 of 50 on the held-out layouts, which are different layouts. The box-picking "
  "skill never passed the rule and was admitted under decision 0014 (Section 4.1).")
tab("Table B1. Frozen skills: held-out successes of 50 (deterministic, layouts 20000–20049), "
    "re-scored in the latest regression check; the ten with an earlier recorded score were unchanged.",
    ["Skill", "Level", "Held-out", "Used in"],
    [
        ["pick up key (`get_key`)", "0", "50/50", "Unlock, DoorKey, UnlockPickup"],
        ["open door (`open_door`)", "0", "50/50", "Unlock, DoorKey, UnlockPickup"],
        ["go to goal (`go_to_goal`)", "0", "46/50", "DoorKey"],
        ["drop object (`drop_held`)", "0", "50/50", "UnlockPickup"],
        ["pick up box (`pickup_box`)", "0", "41/50", "UnlockPickup (exception)"],
        ["pick up yellow key (`get_key_yellow`)", "0", "47/50", "key-colour choice task"],
        ["pick up blue key (`get_key_blue`)", "0", "43/50", "key-colour choice task"],
        ["open door, two-key room (`open_door_tk`)", "0", "47/50", "key-colour choice task"],
        ["unlock door (`unlock_door`)", "1", "49/50", "Unlock (top level), DoorKey, UnlockPickup"],
        ["DoorKey skill (`solve_doorkey`)", "2", "50/50", "DoorKey (top level)"],
        ["UnlockPickup skill (`unlock_pickup`)", "2", "49/50", "UnlockPickup (top level)"],
    ], [3.8, 0.8, 1.2, 3.6])
# [U15, U16, U14]

p("Table B2 gives the full retention matrix of Figure 2, with the run in which the correct "
  "top-level skill is supplied instead of recognised. Two further flat seeds (45 and 46) scored "
  "0 of 100 on both Unlock and DoorKey after their UnlockPickup stage.")
tab("Table B2. Retention: successes per 100 common layouts (210000–210099), training seeds "
    "42 / 43 / 44, deterministic.",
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

p("Table B3 gives the recogniser's choices after all three tasks were added. A wrong choice runs "
  "another task's top-level skill; \"none\" means no task reached the confidence threshold.")
tab("Table B3. Recogniser after three tasks, per 100 episodes (layouts 210000–210099), seeds "
    "42 / 43 / 44.",
    ["Task", "Correct", "Wrong", "None", "Mean steps to decision"],
    [
        ["Unlock", "98 / 96 / 99", "2 / 3 / 1", "0 / 1 / 0", "18.6–18.7"],
        ["DoorKey", "100 / 100 / 100", "0 / 0 / 0", "0 / 0 / 0", "8.7"],
        ["UnlockPickup", "100 / 100 / 97", "0 / 0 / 3", "0 / 0 / 0", "19.0"],
    ], [1.8, 2.0, 1.6, 1.4, 2.6])
# [K2, X2; w8_w4b_common_map.json stage-3 rows: wrong_root, unknown]

p("Table B4 gives the autoencoder's results on the original scenes. The false-alarm rate is the "
  "share of known-task episodes flagged as new; the recall is the share of new-task episodes "
  "flagged.")
tab("Table B4. Autoencoder novelty by held-out task (original scenes, three seeds, 100 episodes per "
    "task).",
    ["Held-out task", "AUC, shared", "AUC, one per task", "Recall", "False alarms"],
    [
        ["DoorKey", "0.992–0.998", "0.994–0.996", "1.00", "0.04"],
        ["Unlock", "0.53", "0.06–0.18", "0.06", "0.01"],
        ["UnlockPickup", "0.971–0.973", "0.972–0.974", "0.81–1.00", "0.03"],
    ], [2.0, 1.8, 2.0, 1.6, 1.8])
# [N1-N3; ae_plan_s*/report.json rows, variant original]

p("Table B5 shows which skill was running when the DoorKey hierarchy failed in larger rooms.")
tab("Table B5. DoorKey skill in larger rooms (50 episodes each, layouts 212000–212049, top-level "
    "skill supplied, deterministic): failures by the skill active at the end.",
    ["Room", "Successes", "go to goal", "pick up key", "open door"],
    [
        ["6x6", "50/50", "—", "—", "—"],
        ["8x8", "18/50", "22", "7", "3"],
        ["16x16", "3/50", "17", "29", "1"],
    ], [1.6, 1.8, 1.8, 1.8, 1.8])
# [S1, S2]

# ------------------------------------------------------------------------------------
h2("C. Training Settings")
tab("Table C1. Training settings (PPO for primitives, masked PPO for composites, GRU recogniser).",
    ["Setting", "Primitives", "Composites"],
    [
        ["Parallel environments", "8", "8"],
        ["Steps per update per environment", "256", "64"],
        ["Batch size; epochs per update", "256; 4", "64; 4"],
        ["Learning rate; discount; GAE λ", "3e-4; 0.99; 0.95", "3e-4; 0.99; 0.95"],
        ["Clip range; entropy coefficient", "0.2; 0.01", "0.2; 0.01"],
        ["Network (hidden layers)", "147 → 64 → 64", "147 → 64 → 64 (library default)"],
        ["Recogniser", "GRU, hidden size 64, window of 20 observations, confidence threshold 0.6", ""],
    ], [3.6, 3.0, 3.0])
# [X4, M11, K10]

# ------------------------------------------------------------------------------------
h2("D. Cost Arithmetic and Compute")
p("Costs are environment steps of training; evaluation episodes are counted on neither side "
  "unless stated. The UnlockPickup recipe multiplies the box-picking skill's cost by 10/6 because "
  "6 of 10 training runs met the rule used to choose one.")
tab("Table D1. Training cost in environment steps.",
    ["Item", "Environment steps"],
    [
        ["UnlockPickup, new skills: drop 30,000 + box (1,001,472 + 372,063) × 10/6 + selector 55,412–60,205", "2,374,637–2,379,430"],
        ["  plus the reused door-unlocking skill (411,817)", "about 2.79 million"],
        ["UnlockPickup, flat PPO per run (0/50, censored)", "> 3,000,320"],
        ["  ratio flat / hierarchy, lower bound", "≥ 1.26"],
        ["Unlock and DoorKey together: hierarchy (re-measured; as built)", "561,756–570,536; 773,955"],
        ["Unlock and DoorKey together: flat PPO", "650,000–900,000"],
        ["Box-picking skill, all research runs", "28,549,749"],
        ["New DoorKey skill over four frozen skills, own (library 611,817 not included)", "33,741–46,945"],
        ["New single skill on the whole DoorKey task", "300,000–480,000"],
        ["Sequential flat PPO, cumulative (5 seeds, middle-half mean): Unlock; DoorKey; UnlockPickup",
         "644,467; > 1,018,764; > 4,597,484"],
    ], [7.0, 3.0])
# [C1-C5, G1, G3, C4]

tab("Table D2. Recorded training time and the energy estimate (energy not measured).",
    ["Item", "Value"],
    [
        ["Training runs up to Progress Report II", "25.8 process-hours"],
        ["Training runs since (sequential flat PPO, growth test, ball experiments, recurrent flat PPO, key-skill retraining)", "10.5 process-hours"],
        ["Total recorded (lower bound)", "about 36.3 process-hours"],
        ["Energy at an assumed 90 W per process", "about 3.3 kWh"],
        ["Emissions at 0.4 kg CO₂ per kWh", "about 1.3 kg CO₂e"],
        ["Proposal's estimate per full run", "10–30 GPU-hours, 1.5–4.5 kWh"],
    ], [7.0, 3.0])
# [E1-E4, E6]

# ------------------------------------------------------------------------------------
h2("E. Glossary")
tab(None, ["Term", "Meaning in this report"], [
    ["Acceptance rule", "A skill is accepted when it succeeds in at least 90 % of 50 stopping layouts, with a Wilson 95 % lower bound of at least 80 % (46 of 50), in two evaluations in a row."],
    ["Available skill", "Under the default (goal-only) mask, a child skill whose goal has not been reached yet."],
    ["AUC", "Area under the ROC curve: how well a score separates two groups; 1.0 is perfect, 0.5 is chance, below 0.5 is inverted."],
    ["Autoencoder", "A network trained to reproduce its input; its reconstruction error serves as a novelty score."],
    ["Censored", "A run stopped at its step budget without passing its criterion; its true cost is only known to exceed the budget."],
    ["Composite skill", "A skill whose policy chooses which existing skill (its child) runs next."],
    ["Deterministic execution", "Each policy takes its most likely action; the default for every rate in this report. Sampled execution draws the action from the policy's distribution."],
    ["Development layouts; final test set", "Development layouts are all layouts used so far; the final test set is a reserved set, never run, to be opened once for the Final Report."],
    ["Environment step; episode", "One action in the environment; one attempt at a task, ending at its goal or its time limit."],
    ["Flat PPO", "The baseline: one PPO network trained directly on a task's reward, with the same input and network size."],
    ["Frozen", "A skill whose weights never change again; it can still be run by later skills."],
    ["Held-out, stopping and fresh layouts", "Stopping layouts (50) decide acceptance; held-out layouts (50) give a skill's quoted score; fresh layouts (100 or 500) are used for tests fixed in advance."],
    ["Lateral connection", "In Progressive Networks, a learned link through which a new network reads the hidden layers of an earlier, frozen one."],
    ["Mask (goal-only; strict)", "The set of children a composite may choose at a moment. Goal-only (default): any child whose goal is not reached. Strict (control): also its start condition must hold."],
    ["Option", "A temporally extended action: a skill with its own start and end conditions, chosen by a higher-level policy."],
    ["Primitive skill", "A skill whose policy chooses MiniGrid actions directly."],
    ["Recogniser", "The GRU network that identifies the running task from the last 20 observations and starts its top-level skill."],
    ["Replay", "Retraining a network on stored data of earlier tasks, so it keeps them."],
    ["Shared opening", "The door-unlocking skill, run at the start of every episode while the recogniser decides."],
    ["Stack of active skills", "The top-level skill, its chosen child, and so on down to the primitive that acts."],
    ["Top-level skill", "The skill that solves a whole task: the door-unlocking skill for Unlock, the DoorKey skill and the UnlockPickup skill for the other two."],
    ["Wilson interval", "A confidence interval for a success rate measured on a finite number of episodes [20]."],
    ["Abbreviations", "RL: reinforcement learning. PPO: proximal policy optimisation [12]. GRU: gated recurrent unit [10]. ROC: receiver operating characteristic. CPU, GPU: central and graphics processing unit. CO₂e: carbon-dioxide equivalent. kWh: kilowatt-hour."],
], [2.5, 7.5])

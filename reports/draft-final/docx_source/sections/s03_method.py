# Section 3. Claims rows in brackets after each paragraph (comments only).

h1("METHODOLOGY")
p("The system has two layers: a library of skills that act in the environment, and a recogniser "
  "that decides which task is running and so which top-level skill to start (Figure 2). This "
  "section defines the terms the results use: skill, acceptance rule, freezing, mask, the stack "
  "of active skills, the shared opening and the layout sets. It ends with the simplifying "
  "assumptions the system rests on.")

fig("system", 6.3,
    "Figure 2. The system. (a) At the start of an episode a shared skill runs while the recogniser "
    "reads the observations; (b) the frozen skills of the three known tasks; (c) the stack of "
    "active skills at one moment of a DoorKey episode.")

# ------------------------------------------------------------------------------------
h2("3.1 Skills Are Trained, Accepted by a Fixed Test, Then Frozen")
p("A skill is a small neural-network policy together with three conditions: a start condition "
  "(where it may begin), a goal (the condition that ends it successfully) and a time limit in "
  "environment steps. A primitive skill chooses MiniGrid actions directly: turn left or right, "
  "move forward, pick up, drop, or toggle (open a door). A composite skill instead chooses which "
  "existing skill to run next; those skills are its children, and the composite's learned policy "
  "is called its selector. An episode is one attempt at a "
  "task on a randomly generated layout; it ends when the task's goal is reached or its time "
  "limit runs out. Every policy sees only the agent's partial view, a 7×7 patch of cells with "
  "three values each (object, colour and state), normalised to 147 numbers; it is never told "
  "the task's name.")
# [M5, X7]

p("Every skill is trained on its own goal, never on the task's reward. It receives "
  "1 − 0.9 × (steps used / time limit) when its goal is reached and 0 otherwise, so a faster "
  "success earns more. Primitives are trained with proximal policy optimisation (PPO) [12], a "
  "standard policy-gradient method, using Stable-Baselines3 [23]; each network has two hidden "
  "layers of 64 units. The goals and start conditions are written by us (assumption A1).")
# [M4, M6, M7]

p("A skill is accepted when it passes a fixed test, and then frozen. After each round of "
  "training it is run on the same 50 layouts, the stopping layouts. It is accepted when it "
  "succeeds in at least 90 % of them and the lower end of the Wilson 95 % interval [20], a "
  "conservative estimate of the true success rate from 50 episodes, is at least 80 % (at least 46 of 50 successes), in two evaluations in a row at least one training "
  "update apart. Its quoted score comes from 50 different layouts, the held-out layouts. A "
  "frozen skill's weights never change again, but it can still be run, alone or as the child of "
  "a later skill. Freezing is what protects old skills: a frozen skill cannot forget, because "
  "nothing updates it. One skill, for picking up the box, was frozen under an exception to this "
  "rule (Section 4.1).")
# [M1, M2, M3]

p("Unless stated otherwise, every success rate in this report is measured in deterministic "
  "execution: each policy takes its most likely action instead of sampling an action from its "
  "probability distribution. Results are given as counts, such as 49 of 50 episodes, with the "
  "layout set they come from.")
# [conventions]

# ------------------------------------------------------------------------------------
h2("3.2 Higher Skills Choose Among Frozen Lower Skills")
p("A composite skill makes one decision per child run: it picks a child, the child runs until its "
  "own goal is reached or its time limit runs out, and then the composite picks again. Each such "
  "decision is one step of the composite's training, which uses masked PPO [22], PPO restricted "
  "to the choices allowed at that moment. Any earlier frozen skill, at any level, can be a child, "
  "and one skill may have several parents: the door-unlocking skill, whose own children are the "
  "key-fetching and door-opening skills, has two (Figure 2b). A "
  "primitive is at level 0, and a composite is one level above its highest child.")
# [M7, U10]

p("A mask decides which children are allowed at a given moment. Under the default mask, which we "
  "call goal-only, a child is available while its goal has not been reached yet; we call such a "
  "child an available skill. Under the strict mask, used only as a control, a child must also "
  "satisfy its start condition; on our tasks this leaves exactly the next skill in the task's "
  "order. Each time a composite runs, it may make only a fixed number of choices of its own, so "
  "it cannot keep retrying a child that fails. Which skills a composite may choose from is "
  "declared by us (assumption A2); the composite learns only which one to run next.")
# [M9, M10, M8]

# ------------------------------------------------------------------------------------
h2("3.3 One Stack of Active Skills Runs a Hierarchy of Any Depth")
p("At run time the active skills form a stack: the top-level skill, the child it chose, that "
  "child's own choice, and so on down to the primitive that acts (Figure 2c). At every "
  "environment step the goals and time limits are checked from the top down; a finished skill "
  "and everything below it are removed, and selection descends again until a primitive is on top. "
  "A chosen child therefore keeps control until its goal is reached, its time limit runs out, or "
  "a skill above it ends. Nothing in the design fixes the number of levels, but we tested no more than three: our deepest hierarchy "
  "has three (the DoorKey skill, the door-unlocking skill, and a primitive).")
# [L10 via U12]

# ------------------------------------------------------------------------------------
h2("3.4 A Recogniser Selects the Top-Level Skill")
p("The agent is not told which task it faces. At the start of every episode the same frozen "
  "skill, the door-unlocking skill, runs on every task; we call this the shared opening (Figure "
  "2a). Meanwhile a recogniser, a GRU network [10] that reads the last 20 observations, assigns a "
  "probability to each of the three known tasks. When the opening has finished and one "
  "probability exceeds a confidence threshold of 0.6, the most probable task is taken and its "
  "top-level skill takes over: the door-unlocking skill for Unlock, "
  "the DoorKey skill and the UnlockPickup skill for the other two. The opening is needed because "
  "some Unlock and UnlockPickup layouts look identical until the door is open (Section 4.3). "
  "The demo viewer (Figure 4) and a separate check on 100 fresh layouts per task (211000–211099) "
  "use a calibrated version of the same recogniser: its probabilities are rescaled with a "
  "temperature fitted on validation layouts and the threshold is 0.5. On those layouts it matched "
  "the run with the correct top-level skill given on Unlock and DoorKey (98 and 100 of 100) and came "
  "within one episode of it on UnlockPickup (98, 98 and 97 of 100 against 98).")
# [K4, K10, R3, X8, K12]

p("If no task passes the threshold, no top-level skill starts and the episode normally fails. The "
  "recogniser is trained on 500 layouts per task, all different from the test layouts. It is "
  "retrained each time a task is added, on stored observation episodes of all tasks seen so far. Keeping old data in this way is called replay; the Proposal excluded it, "
  "and we use it only here (assumption A7). An autoencoder was also trained to flag new "
  "tasks, but it is not connected to the running system (Section 4.5).")
# [K8, N4]

# ------------------------------------------------------------------------------------
h2("3.5 Training Order, Baseline and Test Layouts")
p("The tasks were added in the order Unlock, DoorKey, UnlockPickup. For each task we declared "
  "the new skills it needs, trained them from the bottom up, froze each when it passed the "
  "acceptance rule, and then retrained the recogniser. The baseline, flat PPO, is one network "
  "trained with PPO directly on a task's own reward, with the same input and the same network "
  "size as one of our skills (our system has one such network per skill). It is accepted by the "
  "same rule on its own stopping layouts. In "
  "the retention test it is trained on the same three tasks in the same order, each stage "
  "continuing from the previous stage's weights, until it passes the acceptance rule or reaches "
  "its step budget.")
# [X5]

p("Two kinds of seed appear in the results. A training seed fixes the random start of one "
  "training run. For a composite skill it changes only the selector, and for our whole system "
  "only the recogniser, because the frozen skills below are shared; for flat PPO it changes the "
  "whole network. A layout seed fixes one "
  "generated layout. Every layout is generated from a numbered seed, and each kind of test uses its own range of "
  "seeds: stopping and held-out layouts (50 each, the same two ranges for every skill); fresh layouts (50 to 500) for "
  "further tests; and, for the retention test, one common set of "
  "100 layouts per task, used for both systems. A further set is reserved as the final test set. "
  "It has never been run, no number in this report comes from it, and it will be opened once, "
  "for the Final Report. All layouts except the final test set are called development layouts. "
  "Table 2 lists the training settings.")
tab("Table 2. Training settings (PPO for primitives, masked PPO for composites, GRU recogniser).",
    ["Setting", "Primitives", "Composites"],
    [
        ["Parallel environments", "8", "8"],
        ["Steps per update per environment", "256", "256 (door-unlocking, DoorKey); 64 (UnlockPickup, the added DoorKey skill of Section 4.1)"],
        ["Batch size; epochs per update", "256; 4", "256 or 64, as above; 4"],
        ["Time limit, environment steps", "30 (drop), 60 (door-opening), 120 (others)", "240 (door-unlocking), 360 (DoorKey), 288 (UnlockPickup)"],
        ["Choices allowed per run", "—", "8"],
        ["Learning rate; discount factor; generalised advantage estimation λ", "3e-4; 0.99; 0.95", "3e-4; 0.99; 0.95"],
        ["PPO clip range; entropy bonus weight", "0.2; 0.01", "0.2; 0.01"],
        ["Network (hidden layers)", "147 → 64 → 64", "147 → 64 → 64 (Stable-Baselines3 default)"],
        ["Recogniser", "GRU, hidden size 64, window of 20 observations, confidence threshold 0.6 (0.5 after calibration, demo only)", ""],
    ], [3.6, 3.0, 3.0])
# [X4, M11, K10]


# [M3, X10, decision 0015]

# ------------------------------------------------------------------------------------
h2("3.6 Simplifying Assumptions")
p("The system rests on eight simplifying assumptions, each chosen to fit a working system into "
  "the time available:")
b("**A1. Subgoals are written by us.** Each skill's goal and start condition are declared by "
  "hand. Discovering them automatically is a research field of its own (option-critic [16], "
  "eigenoptions [17], which derive options from the structure of the state space, skill chaining [18], DIAYN, \"diversity is all you need\" [19]); we take it as given.")
b("**A2. The structure is declared by us.** Which lower skills a higher skill may use is declared "
  "by hand; the higher skill learns only which one to run next. The library does not grow by "
  "itself.")
b("**A3. One task per episode.** The task stays the same for a whole episode; a switch in the "
  "middle of an episode is not handled.")
b("**A4. New tasks are announced.** The user declares a new task. The autoencoder's novelty score "
  "is not connected to the running system: it neither triggers growth nor appears in the demo, "
  "because it failed its pre-set criterion (Section 4.5).")
b("**A5. Retention by freezing.** Old skills are kept by freezing their weights, so the skills "
  "themselves cannot forget; what we measure is whether the whole system, recognition included, "
  "still performs the old tasks.")
b("**A6. One task family.** All tasks come from MiniGrid's key-door-box family and are trained "
  "in 6x6 rooms; the system knows three top-level tasks.")
b("**A7. Replay in the recogniser only.** The recogniser is retrained with stored data of earlier "
  "tasks; the skills use none. The Proposal excluded replay-based methods, so this is a deviation "
  "from it.")
b("**A8. One shared opening.** Every known task starts with the same opening skill, the "
  "door-unlocking skill. The recogniser needs it to tell Unlock from UnlockPickup (Section 4.3); a task that "
  "does not start this way would need another opening.")
# [brief A1-A7; A8 added by Emir 2026-12-19; decisions 0021, 0018, 0019, 0022]

# Section 2. Claims rows in brackets after each paragraph (comments only).

h1("PROBLEM STATEMENT")
p("An agent that meets tasks one after another should keep what it has learned, reuse it as "
  "building blocks for harder tasks, and know which task it faces without being told. Standard "
  "reinforcement learning (RL) agents [2] are trained for one task at a time; when the task changes "
  "they tend to lose earlier knowledge or relearn it from scratch [3].")

p("Continual RL protects old knowledge but does not compose it. Its methods limit forgetting by "
  "penalising changes to weights that mattered for earlier tasks [5], by replaying stored "
  "experience of earlier tasks [6], or by adding a new, separately trained network for each task "
  "while freezing the old ones, as Progressive Networks do [7]. In all of them, earlier knowledge "
  "is something to protect, not a set of skills to combine.")

p("Hierarchical RL composes skills, usually inside one task. An option [11] is a temporally "
  "extended action, a skill with its own start and end conditions, chosen by a higher-level "
  "policy [4]; methods such as option-critic [16] learn options, but within a fixed task and with "
  "a fixed number of them. Classic task hierarchies such as MAXQ [24] already let one subtask "
  "serve several parents, but inside one task whose hierarchy is designed in advance. Recent work "
  "comes closer to our aim: CompoNet, a network of self-composing policies [14], and the "
  "Hierarchical Orchestra of Policies [15] freeze earlier policies and combine them for new "
  "tasks, and Nayyar and Srivastava [13] invent options for continual planning. In the literature "
  "we reviewed for the Proposal (our project proposal in the first course semester) and this "
  "report, we did not find a library that grows, here by "
  "hand-declared steps, across tasks and in which compositions learned for one task are themselves children of skills for "
  "later tasks.")

p("Recognising the task without a label has mostly been studied as novelty detection. An "
  "autoencoder trained on the known tasks flags a new one when it reconstructs the new "
  "observations badly [8, 9]. A library of skills needs a second answer as well: which known task "
  "is running, so that the right top-level skill is started. An error there runs the wrong skill, "
  "however well the skills themselves are kept.")

p("These properties are usually evaluated one at a time: retention on a sequence of tasks, or "
  "reuse of skills within one task. An agent that grows a skill library must show them together, "
  "with the task inferred rather than given, because each depends on the others. "
  "The retention and recognition results of Section 4 are measured that way; the reuse results "
  "give the agent the top-level skill, to test the skills on their own.")

p("This project combines the three requirements: a library of frozen skills that grows task by "
  "task, higher skills that reuse lower ones and become reusable themselves, and a recogniser "
  "that identifies the running task from what the agent observes, without being told. The recogniser is a gated recurrent "
  "unit (GRU) [10], a neural network that reads a sequence of observations; detecting new tasks "
  "by how unfamiliar the observations look, with an autoencoder, follows [8, 9].")

p("We study this in MiniGrid [1], a set of small grid-world tasks in which the agent sees a 7×7 "
  "patch in front of it. Its key-door-box tasks share sub-tasks, so reuse can be measured (Figure 1). In "
  "Unlock the agent must pick up a key and open a locked door; in DoorKey it must then walk to a "
  "goal square; in UnlockPickup it must open the door and pick up a box in the next room; in "
  "BlockedUnlockPickup a ball blocks the door and must be moved first. The first three are the "
  "known tasks of the final system; the fourth is used to find where reuse stops.")

fig("tasks", 6.3,
    "Figure 1. The four tasks at the start of one episode. The agent is the red triangle and the "
    "lighter cells are what it can see; keys, doors, the green goal square, boxes and the blue "
    "ball are drawn in their colours.")

# ------------------------------------------------------------------------------------
h2("2.1 Objectives/Tasks")
p("The Proposal set five objectives, plus a sixth, evaluation on a MiniGrid task sequence, which "
  "is the method of Section 4. Three terms in Table 1 need a word: a Progressive-Network column "
  "is a separate network trained for one task and then frozen; a lateral connection is a learned "
  "link through which a new network reads the hidden layers of an earlier, frozen one, and a "
  "meta-controller is a policy whose actions are choices among skills. At the supervisor meeting of 1 December 2026 the scope was reduced "
  "to a working, demonstrable system, because no time remained to solve open research problems "
  "such as discovering subgoals automatically. Table 1 maps each objective onto that final form; "
  "Section 4 opens with how far each was met.")
# [R6]

tab("Table 1. The Proposal's objectives, with their intended results, and their final form.",
    ["Proposal objective and intended result", "Final form"],
    [
        ["Continual acquisition without interference: one Progressive-Network column per task",
         "Frozen skills; the Progressive-Network lateral connection tested as an option"],
        ["Task detection without labels: an autoencoder flags new tasks, a GRU identifies known ones",
         "The GRU picks the top-level skill; the autoencoder is shown but triggers nothing"],
        ["Hierarchical reuse: earlier skills used as options by a meta-controller",
         "Higher skills choose among frozen lower skills, to any depth"],
        ["Planning over options (stretch goal)", "Not attempted"],
        ["A graphical interface to inspect the agent's decisions", "A recorded-run viewer"],
    ], [5.2, 4.4])

# ------------------------------------------------------------------------------------
h2("2.2 Realistic Constraints")
p("The main constraints were compute and time. All training ran on the team members' laptop "
  "CPUs, without a GPU; the networks are small (two hidden layers of 64 units), too small to "
  "gain much from one. The project ran over two course semesters with a team of five, and the "
  "implementation reported here had one semester; reducing the scope in December was the "
  "response to the time constraint. There was no budget, so all software is "
  "open source.")
# [R5, M6]

p("Economic, environmental and health-safety constraints are minor for a software project that "
  "runs only in simulation; the one resource used is electricity for computation, estimated in "
  "Section 4.9. No engineering standard or code applies beyond the licences of the software we "
  "use. MiniGrid and Streamlit (used for an earlier interface prototype) are under the Apache 2.0 "
  "licence, Gymnasium (the standard environment interface), Stable-Baselines3 "
  "[23] and its extension sb3-contrib under the MIT licence, and PyTorch under a BSD licence; all "
  "allow "
  "research use and the publication of our code.")
# [X3]

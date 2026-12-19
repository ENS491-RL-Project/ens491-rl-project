# Section 2. Claims rows in brackets after each paragraph (comments only).

h1("PROBLEM STATEMENT")
p("An agent that meets tasks one after another should keep what it has learned, reuse it as "
  "building blocks for harder tasks, and know which task it faces without being told. Standard "
  "reinforcement learning (RL) agents are trained for one task at a time; when the task changes "
  "they tend to lose earlier knowledge or relearn it from scratch [2, 3].")

p("Continual RL protects old knowledge but does not compose it. Its methods limit forgetting by "
  "penalising changes to weights that mattered for earlier tasks [5], by replaying stored "
  "experience of earlier tasks [6], or by adding a new, separately trained network for each task "
  "while freezing the old ones, as Progressive Networks do [7]. In all of them, earlier knowledge "
  "is something to protect, not a set of skills to combine.")

p("Hierarchical RL composes skills, usually inside one task. An option [11] is a temporally "
  "extended action, a skill with its own start and end conditions, chosen by a higher-level "
  "policy [4]; methods such as option-critic [16] learn options, but within a fixed task and with "
  "a fixed number of them. Recent work comes closer to our aim: CompoNet [14] and the "
  "Hierarchical Orchestra of Policies [15] freeze earlier policies and combine them for new "
  "tasks, and CHiRP [13] invents options for continual planning. A library in which compositions "
  "are themselves children of later skills was not found in our search.")

p("This project combines the three requirements: a library of frozen skills that grows task by "
  "task, higher skills that reuse lower ones and become reusable themselves, and a recogniser "
  "that identifies the running task from observations alone [8, 9].")

p("We study this in MiniGrid [1], a set of small grid-world tasks in which the agent sees a 7×7 "
  "patch in front of it. Its key-door-box tasks share sub-tasks, so reuse can be measured. In "
  "Unlock the agent must pick up a key and open a locked door; in DoorKey it must then walk to a "
  "goal square; in UnlockPickup it must open the door and pick up a box in the next room; in "
  "BlockedUnlockPickup a ball blocks the door and must be moved first. The first three are the "
  "known tasks of the final system; the fourth is used to find where reuse stops.")

# ------------------------------------------------------------------------------------
h2("2.1 Objectives/Tasks")
p("The Proposal set five objectives, plus a sixth, evaluation on a MiniGrid task sequence, which "
  "is the method of Section 4. At the supervisor meeting of 1 December 2026 the scope was reduced "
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
  "gain much from one. The project had one semester and a team of five; reducing the scope in "
  "December was the response to the time constraint. There was no budget, so all software is "
  "open source.")
# [R5, M6]

p("Economic, environmental and health-safety constraints are minor for a software project that "
  "runs only in simulation; the one resource used is electricity for computation, estimated in "
  "Section 4.9. No engineering standard or code applies beyond the licences of the software we "
  "use. MiniGrid, Gymnasium, Stable-Baselines3 [23] and its contrib package are under the MIT "
  "licence, PyTorch under a BSD licence and Streamlit under the Apache 2.0 licence; all allow "
  "research use and the publication of our code.")
# [X3]

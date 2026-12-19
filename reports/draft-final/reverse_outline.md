# Reverse outline (generated from docx_source/content.py, final draft)

Each section's headings, then each paragraph's first sentence. Checked: every first sentence
serves the section's main point; each paragraph's evidence serves its first sentence.


## EXECUTIVE SUMMARY
- Reinforcement learning agents trained on tasks in sequence tend to forget earlier tasks, rarely reuse what they learned as building blocks, and are usually told which task they face.
- In MiniGrid's key-door-box tasks, each skill is trained once to reach a subgoal we wrote and is frozen when it passes a fixed acceptance test.
- Three findings stand.
- A Progressive-Network connection gave no measurable speed-up;

## PROBLEM STATEMENT
- An agent that meets tasks one after another should keep what it has learned, reuse it as building blocks for harder tasks, and know which task it faces without being told.
- Continual RL protects old knowledge but does not compose it.
- Hierarchical RL composes skills, usually inside one task.
- Recognising the task without a label has mostly been studied as novelty detection.
- These properties are usually evaluated one at a time:
- This project combines the three requirements:
- We study this in MiniGrid [1], a set of small grid-world tasks in which the agent sees a 7×7 patch in front of it.
### 2.1 Objectives/Tasks
- The Proposal set five objectives, plus a sixth, evaluation on a MiniGrid task sequence, which is the method of Section 4.
### 2.2 Realistic Constraints
- The main constraints were compute and time.
- Economic, environmental and health-safety constraints are minor for a software project that runs only in simulation;

## METHODOLOGY
- The system has two layers:
### 3.1 Skills Are Trained Once, Accepted by a Fixed Test, Then Frozen
- A skill is a small neural-network policy together with three conditions:
- Every skill is trained on its own goal, never on the task's reward.
- A skill is accepted when it passes a fixed test, and then frozen.
- Unless stated otherwise, every success rate in this report is measured in deterministic execution:
### 3.2 Higher Skills Choose Among Frozen Lower Skills
- A composite skill makes one decision per child run:
- A mask decides which children are allowed at a given moment.
### 3.3 One Stack of Active Skills Runs a Hierarchy of Any Depth
- At run time the active skills form a stack:
### 3.4 A Recogniser Selects the Top-Level Skill
- The agent is not told which task it faces.
- The recogniser is retrained each time a task is added, on stored observation episodes of all tasks seen so far.
### 3.5 Training Order, Baseline and Test Layouts
- The tasks were added in the order Unlock, DoorKey, UnlockPickup.
- Two kinds of seed appear in the results.
### 3.6 Simplifying Assumptions
- The system rests on seven simplifying assumptions, each chosen to fit a working system into the time available:
- **A1.
- **A2.
- **A3.
- **A4.
- **A5.
- **A6.
- **A7.

## RESULTS & DISCUSSION
- Within the reduced scope set in December (Section 2.1), the system runs end to end and each of the Proposal's objectives has an outcome (Table 3);
### 4.1 Frozen Skills Are Reused Unchanged in New Tasks
- The door-unlocking skill was learned once, on the Unlock task, and then runs unchanged inside two harder tasks.
- On UnlockPickup the hierarchy succeeded in 49 of 50 held-out episodes, where flat PPO succeeded in none (both deterministic).
- Two further qualifications change how the 49 of 50 should be read.
- The learned choice of the next skill matters under the default mask.
- Once its parts exist, a new task can be added in seconds;
### 4.2 Old Tasks Keep Their Success Rate When a Task Is Added
- After three tasks were added one after another, the full system kept every earlier task at its earlier success rate.
- One flat PPO network trained on the same sequence lost its earlier tasks.
- Table 5 gives the full matrix behind Figure 3, together with the run in which the correct top-level skill is supplied instead of recognised.
- The flat network's loss is a collapse while it trains on a task that gives it no reward.
### 4.3 The Recogniser Identifies the Known Task After a Shared Opening
- The recogniser identifies which known task is running in 96 to 100 % of episodes, and on the tasks where its choice matters it is correct in 97 to 100 %.
- It does so only after the shared opening.
- Without the shared opening, Unlock and UnlockPickup cannot be told apart from the first observations.
- Recognition is decided once per episode.
### 4.4 What We Tested and Dropped: the Progressive-Network Connection
- A Progressive-Network lateral connection gave no measurable speed-up, so the final design does without it.
- The difference is not significant, and the test could have detected a reduction of a quarter.
### 4.5 Partial Result: the Autoencoder Flags Only Tasks That Look New
- The autoencoder recognises a task as new when it looks new, but not when its scenes are part of known tasks.
- Novelty detection failed when Unlock was held out, the one task whose scenes all occur in the other two.
### 4.6 Where the System Stops
- Reuse fails when a ball blocks the door.
- The same skills succeed far less often in bigger rooms.
- A choice that depends on colour was not learned.
### 4.7 The Demo: a Recorded-Run Viewer
- A recorded-run viewer shows the system at work, step by step (Figure 4).
- Figure 4 shows one recorded DoorKey episode, which also illustrates the whole method.
### 4.8 How the Results Differ From the Plan and From Related Work
- The results differ from the Proposal's plan in three ways.
- Relative to related work, the contribution is the combination, measured in one running system.
### 4.9 Cost, Carbon Footprint and Economic Feasibility
- Reusing skills lowers the training cost of a new task only where the library already holds most of it.
- Energy was not measured, so the carbon footprint is an estimate.

## IMPACT
- The scientific contribution is a working, end-to-end measured example of a library of frozen skills whose compositions are reused across tasks, with retention and task recognition measured together on the same layouts.
- Technologically, the system shows that a skill library of this kind runs on ordinary laptop CPUs:
- We claim no direct socio-economic or commercial impact:
- Freedom to use:
- The environmental impact is small, about 1.3 kg CO₂e by our lower-bound estimate (Section 4.9).

## ETHICAL ISSUES
- We found no ethical issues of the kinds the course template asks about:

## PROJECT MANAGEMENT
- The plan changed twice:
### 7.1 The Initial Plan
- The Proposal and Progress Report I planned the agent around Progressive Networks:
### 7.2 The October Redesign
- Work on that design made little progress between June and September 2026, and in October we replaced it.
### 7.3 The November Plan
- The November plan aimed at reuse on harder tasks, then at retention and recognition.
### 7.4 The December Re-Scope
- At the supervisor meeting of 1 December 2026 the scope was reduced to a working, demonstrable system.
### 7.5 What We Learned
- Three practices helped most.

## CONCLUSION AND FUTURE WORK
- We built a library of frozen skills for MiniGrid's key-door-box tasks, in which higher skills choose among frozen lower skills and a recogniser selects which top-level skill to run.
- These results have clear limits.
- The next steps follow from these limits:
- grow the library automatically, choosing the children of a new skill instead of declaring them;
- discover subgoals instead of writing them, using option-discovery methods [16–19];
- recognise a change of task in the middle of an episode;
- compare against a fair continual-learning baseline, such as weight penalties [5], replay [6] or a method that recombines frozen policies [14], on the same task sequence;
- make the skills robust to new objects and larger rooms;
- run the reserved final test once, for the Final Report.
- For real-world use the main gain would come from reuse:

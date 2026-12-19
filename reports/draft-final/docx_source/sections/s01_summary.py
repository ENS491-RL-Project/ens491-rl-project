# Section 1: written last. About 250 words, no citations.

h1("EXECUTIVE SUMMARY")
p("Reinforcement learning agents trained on tasks in sequence tend to forget earlier tasks, rarely "
  "reuse what they learned as building blocks, and are usually told which task they face. This "
  "project built an agent that keeps a growing library of skills, composes them, and recognises "
  "the running task by itself.")
p("In MiniGrid's key-door-box tasks, each skill is trained once to reach a subgoal we wrote and "
  "is frozen when it passes a fixed acceptance test. Higher skills learn which frozen lower skill "
  "to run next (three levels deep in our tasks). A recurrent network watches the start of each "
  "episode, identifies which of three known tasks is running, and starts that task's top-level "
  "skill. A recorded-run viewer shows every step.")
p("Three findings stand. Frozen skills are reused unchanged: the UnlockPickup hierarchy, built "
  "on an earlier door-unlocking skill, succeeded in 49 of 50 held-out episodes, where a single "
  "network trained on the task's reward succeeded in none within its budget; the comparison "
  "favours our hand-written subgoals, the 49 is in effect one run, and one skill was admitted "
  "under a documented exception. After three tasks were added, the system still performed every "
  "earlier task at its earlier rate; the skills are frozen, so this tests only the recogniser, "
  "an easy test on these tasks, while a single network trained on the same sequence collapsed "
  "(scored, like everything here, with deterministic actions only). "
  "The recogniser identified the task in 96–100 % of episodes, but only after a shared opening "
  "that, in the simplest task, already completes it.")
p("A Progressive-Network connection gave no measurable speed-up; an autoencoder flagged only "
  "tasks that look new. Structure is declared by hand, the recogniser keeps old data, the skills "
  "fail in larger rooms or with a ball in the way, and all results come from development layouts; "
  "the final test is still to run.")

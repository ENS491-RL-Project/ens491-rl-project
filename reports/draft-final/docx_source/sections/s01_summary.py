# Section 1: written last. About 250 words, no citations.

h1("EXECUTIVE SUMMARY")
p("Reinforcement learning agents are usually trained for one task at a time. When tasks arrive "
  "in sequence they tend to forget earlier ones or relearn them, and they rarely reuse what they "
  "learned as building blocks. This project built an agent that keeps a growing library of "
  "skills, composes them, and recognises which task it faces without being told.")
p("In MiniGrid's key-door-box tasks, each skill is trained once to reach a subgoal we wrote and is "
  "frozen when it passes a fixed acceptance test. Higher skills learn which frozen lower skill to "
  "run next, with no fixed limit on depth (three levels in our tasks). A recurrent network "
  "watches the start of each episode, identifies which of three known tasks is running, and "
  "starts that task's top-level skill. A recorded-run viewer shows every step.")
p("Three findings stand. First, frozen skills are reused unchanged: the UnlockPickup hierarchy, "
  "built on a door-unlocking skill learned earlier, succeeded in 49 of 50 held-out episodes, where "
  "a single network trained only on the task's reward succeeded in none within its budget. The "
  "comparison favours us (our subgoals are hand-written), the 49 is in effect one run, and one "
  "of its skills was admitted under a documented exception. Second, after three tasks were "
  "added in sequence the full system still performed every earlier task at its earlier success "
  "rate. The skills are frozen and cannot change, so this tests whether the recogniser still "
  "starts the right skill; a single network trained on the same sequence collapsed on its earlier "
  "tasks while training on a task that gave it no reward. Third, the recogniser identified the known task in 96–100 % of episodes, but "
  "only after a shared opening that, in the simplest task, already completes it.")
p("A Progressive-Network connection gave no measurable speed-up and was dropped; an autoencoder "
  "flagged only tasks that look new. Subgoals and structure are declared by hand, the recogniser "
  "keeps data of old tasks, the skills fail in larger rooms or with a ball in the way, and every "
  "result comes from development layouts; the reserved final test is still to run.")

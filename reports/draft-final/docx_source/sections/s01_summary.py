# Section 1: written last. About 250 words, no citations.

h1("EXECUTIVE SUMMARY")
p("Reinforcement learning agents trained on tasks in sequence tend to forget earlier tasks, rarely "
  "reuse what they learned as building blocks, and are usually told which task they face. This "
  "project built an agent that keeps a growing library of skills, composes them, and recognises "
  "the running task by itself.")
p("In MiniGrid's key-door-box tasks, each skill is trained to reach a subgoal we wrote and "
  "is frozen when it passes a fixed acceptance test. Higher skills learn which frozen lower skill "
  "to run next (three levels deep in our tasks). A recurrent network watches the start of each "
  "episode, identifies which of three known tasks is running, and starts that task's top-level "
  "skill. A viewer shows every step, of recorded episodes and of episodes run live.")
p("Three findings stand. Frozen skills are reused unchanged: the UnlockPickup hierarchy, built "
  "on an earlier door-unlocking skill, succeeded in 49 of 50 episodes on layouts not used in training, where a "
  "single network trained on the task's reward succeeded in none within its budget. The comparison "
  "favours our hand-written subgoals; our three training runs behaved identically, so they count as "
  "one; and one skill had failed our acceptance test and was admitted by an exception. Adding tasks does not break the earlier ones end to end: the "
  "skills are frozen and the two old tasks easy to recognise, but a single network trained on "
  "the same sequence fell to 0 on at least one old task in every run (deterministic actions). "
  "The recogniser identified the task in 96–100 of 100 episodes per task, but only after a shared opening "
  "that, in the simplest task, already completes it.")
p("Letting a new skill read the internal features of a frozen one (the Progressive-Network "
  "connection) gave no measurable speed-up; an autoencoder flagged only "
  "tasks that look new. Structure is declared by hand, the recogniser keeps old data, the skills "
  "succeed far less often in larger rooms or with a ball in the way, and all results come from layouts used during development; "
  "the final test is still to run.")

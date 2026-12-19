# Section 8. Claims rows in brackets after each paragraph (comments only).

h1("CONCLUSION AND FUTURE WORK")
p("We built a library of frozen skills for MiniGrid's key-door-box tasks, in which higher skills "
  "choose among frozen lower skills and a recogniser selects which top-level skill to run. Three "
  "findings stand. Frozen skills are reused unchanged in new tasks: on UnlockPickup the hierarchy "
  "succeeded in 49 of 50 held-out episodes, against 0 of 50 for flat PPO stopped at its budget; "
  "the hierarchy had hand-written subgoals and structure, the three runs behind the 49 act "
  "identically, and one of its skills was admitted under an exception. Under the default mask the "
  "learned choice of the next skill beats random choice among the available skills, and it "
  "matches the order that the strict mask hand-codes. "
  "Adding tasks does not break the earlier ones end to end: both old tasks stayed at their "
  "earlier success rate. The skills cannot forget by construction, and the two old tasks are easy "
  "for the recogniser, so the informative part is the comparison with flat PPO. One flat PPO network, trained on the same sequence, ended at 0 on DoorKey in "
  "all three seeds (one had never passed it) and on Unlock in two. The recogniser identified the known task in 96 to 100 % of "
  "episodes, after a shared opening.")
# [U1, U2, U3, U4, T1, T2, T5, T6, K2]

p("These results have clear limits. Subgoals and the structure of the hierarchy are declared by "
  "hand. The skills retain by construction, and the recogniser keeps data of old tasks (replay). "
  "All tasks come from one family in small rooms; larger rooms and a ball in the room break the "
  "skills. Every known task starts with the same opening skill, on which recognition relies; tasks without a "
  "common start would need another opening. The flat comparison, scored deterministically "
  "only, shows plain PPO losing old tasks, in four of five runs while it trains on a task that "
  "gives it no reward; it is not a tuned continual-learning baseline. Every number in this draft "
  "comes from development layouts; the reserved final test set will be run once, for the Final "
  "Report.")

p("The next steps follow from these limits:")
b("grow the library automatically, choosing the children of a new skill instead of declaring them;")
b("discover subgoals instead of writing them, using option-discovery methods [16–19];")
b("recognise a change of task in the middle of an episode;")
b("compare against a fair continual-learning baseline, such as weight penalties [5], replay [6] "
  "or a method that recombines frozen policies [14], on the same task sequence;")
b("make the skills robust to new objects and larger rooms;")
b("plan over skills, the Proposal's stretch goal;")
b("run the reserved final test once, for the Final Report.")

p("For real-world use the main gain would come from reuse: the cost of a new task falls when most "
  "of it is already in the library, as the DoorKey example of Section 4.1 shows, and the system "
  "already runs on ordinary CPUs with little energy.")

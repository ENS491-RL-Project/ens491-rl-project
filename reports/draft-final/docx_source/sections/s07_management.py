# Section 7. Claims rows in brackets after each paragraph (comments only).

h1("PROJECT MANAGEMENT")
p("The plan changed twice: a redesign in October 2026 and a reduction of scope in December 2026. "
  "This section tells how and why, then what we learned about managing the work. The five-person "
  "team ran the work streams in parallel throughout. Table 6 gives the timeline.")

tab("Table 6. Timeline of the project.",
    ["Date", "Event"],
    [
        ["24 May 2026", "Progress Report I: Progressive-Network design; its second column not yet passing on FourRooms, a navigation task"],
        ["June–September 2026", "Little progress on the first design (summer)"],
        ["1–2 October 2026", "Redesign: skill library and stack; DoorKey hierarchy at three levels frozen"],
        ["October 2026", "Box-picking skill fails the acceptance rule under two training set-ups"],
        ["15 November 2026", "Third set-up also fails; the box-picking skill admitted by an exception; UnlockPickup hierarchy; lateral-connection test; Progress Report II"],
        ["29 November 2026", "Recogniser with the shared opening; autoencoder test; ball experiments; DoorKey added over frozen skills"],
        ["1 December 2026", "Supervisor meeting: scope reduced to a working, demonstrable system"],
        ["7–8 December 2026", "Retention test against sequential flat PPO; repeat of the flat collapse; cost comparison"],
        ["19 December 2026", "Recorded-run viewer; bigger-room test"],
        ["20 December 2026", "Live scenes in the viewer (any layout, adding a task); viewer redesigned for projection"],
        ["20 December 2026", "This Draft Final Report"],
        ["3 January 2027", "Final Report, with the one run on the reserved final test set"],
    ], [2.4, 7.6])

h2("7.1 The Initial Plan")
p("The Proposal and Progress Report I planned the agent around Progressive Networks: one network "
  "column per task, with lateral connections from earlier, frozen columns; an autoencoder to "
  "detect new tasks; a GRU to identify known ones; and a separate meta-controller choosing among "
  "frozen columns as options. A multi-level hierarchy was a later-phase stretch goal, and the "
  "first Progressive-Network experiments ran on FourRooms, a navigation task.")
# [PR-II content.py lines 139-146; X6]

h2("7.2 The October Redesign")
p("Work on that design made little progress between June and September 2026, and in October we "
  "replaced it. Three reasons decided it. The Progressive-Network part sat first on the critical "
  "path, and its second column never passed its test on FourRooms, so everything else waited "
  "behind it. The supervisor had asked, in April, for a controller that can call controllers to "
  "any depth as the priority, while the plan had made it a stretch goal. And the plan had left "
  "open how levels are created and how the end of a skill passes up through levels. The new "
  "design is the one of Section 3: every learned skill, primitive or composite, is frozen and "
  "can then be chosen by later skills. Its stack of active skills and the first three-level "
  "hierarchy, for DoorKey, were working on 1 and 2 October 2026. Progressive Networks moved off "
  "the critical path, to be tested as an option, and FourRooms was removed from it.")
# [X6, Z3]

h2("7.3 The November Plan")
p("The November plan aimed at reuse on harder tasks, then at retention and recognition. Reuse on "
  "UnlockPickup took most of the time: the box-picking skill failed the acceptance rule under "
  "three training set-ups (choices of the start states and time limit it is trained with) and "
  "was finally admitted under a documented exception (Section 4.1). The lateral-connection test and the first version of the recogniser ran in "
  "parallel. Progress Report II, on 15 November, reported this state and planned the retention "
  "test, recognition inside the running system, and automatic growth of the library.")
# [PR-II; status.md W1a/W1b rows]

h2("7.4 The December Re-Scope")
p("At the supervisor meeting of 1 December 2026 the scope was reduced to a working, demonstrable "
  "system. The supervisor judged that no time was left to solve open research problems, such as "
  "discovering subgoals or growing the library automatically, and asked for a demonstration "
  "instead. These problems, together with repairing the reuse that had failed on BlockedUnlockPickup, moved to future "
  "work. The remaining weeks went to the retention test against flat PPO, recognition inside the "
  "running system, and the viewer. Table 7 compares the plan with the outcome.")
# [R6]

tab("Table 7. What was planned and what was done.",
    ["Item", "Planned in", "Outcome"],
    [
        ["Progressive-Network columns", "Proposal", "Replaced by the skill library in October"],
        ["Progressive-Network lateral transfer", "Proposal", "Tested; dropped (no measurable benefit)"],
        ["Autoencoder novelty detection", "Proposal", "Partial; failed its pre-set criterion, triggers nothing"],
        ["GRU task identification", "Proposal", "Done for three known tasks"],
        ["Hierarchical reuse of skills", "Proposal", "Done on DoorKey and UnlockPickup"],
        ["Reuse on BlockedUnlockPickup", "November plan", "Negative result: a ball breaks the skills"],
        ["Retention test against flat PPO", "November plan", "Done"],
        ["Automatic growth of the library", "Proposal", "Out of scope since December; future work"],
        ["FourRooms", "Progress Report I", "Removed from the critical path in October"],
        ["Planning over options", "Proposal (stretch)", "Not attempted"],
        ["Graphical interface", "Proposal", "Step-by-step viewer, recorded and live"],
    ], [4.2, 2.0, 3.8])

h2("7.5 What We Learned")
p("Three practices helped most. Writing a pass criterion down before running an experiment "
  "kept us from reading results to fit our hopes, and let a negative result end a line of work "
  "quickly. Where we changed a rule after a failure, as for the box-picking skill, the change was "
  "written down before it was used and is reported as such. Keeping a table that traces every reported number to its result file made each report "
  "checkable. Recording each design change as a short written decision let parallel work streams "
  "stay consistent with each other. The main lesson on planning is that one hard component, here "
  "the box-picking skill, can take most of a plan's time; a time limit per experiment, set in "
  "advance, would have left more time for the system as a whole.")

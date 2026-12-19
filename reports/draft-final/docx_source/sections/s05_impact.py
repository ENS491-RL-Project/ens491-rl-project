# Section 5.

h1("IMPACT")
p("The scientific contribution is a working, end-to-end measured example of a library of frozen "
  "skills whose compositions are reused across tasks, with retention and task recognition "
  "measured together on the same layouts. It is small: one task family, and a structure declared "
  "by hand. The negative and partial results may also help others: a Progressive-Network lateral "
  "connection gave no measurable speed-up on our tasks, and a reconstruction-based novelty "
  "detector could not flag a task whose scenes are contained in known ones.")

p("Technologically, the system shows that a skill library of this kind runs on ordinary laptop "
  "CPUs: each skill is a small network, and adding a task whose parts already exist took seconds "
  "of training once those parts were trained (Section 4.1). The recorded-run viewer shows which skill the agent chose at "
  "each step and what the recogniser believed, which matters for any system whose behaviour must be explained.")

p("We claim no direct socio-economic or commercial impact: the result is a research prototype in "
  "a simulated grid world. In the longer term, agents that keep and reuse skills could lower the "
  "cost of training robots or software agents on many related tasks; our results support this "
  "only for new tasks built mostly from existing parts.")

p("Freedom to use: all software we build on is open source under permissive licences "
  "(Section 2.2), and we found no blocker to using or publishing our code. No patent search was "
  "carried out, since this is research and not a product.")

p("The environmental impact is small, about 1.3 kg CO₂e by our rough estimate (Section 4.9). The "
  "contribution to circularity is reuse: a skill is trained once and then used, unchanged, by "
  "every later task that needs it, instead of being retrained.")
# [E4]

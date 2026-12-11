# Interview prep: questions the panel is likely to ask

**1. Why this project?**
I kept forgetting DSA after exam breaks, and topics that *felt* familiar turned out to be gone. So I modelled my own forgetting.

**2. What does "half-life" mean?**
The number of days until the chance of recalling a topic falls to half. Recall = 2^(−days/h). After h days it's 50%, after 2h days 25%.

**3. Why exponential decay?**
Ebbinghaus's forgetting curve. Memory loss is fast at first and then slows. It's the standard assumption in spaced repetition (Duolingo HLR, Anki/FSRS).

**4. How is HLR trained?**
log2(h) = θ·x, so h = 2^(θ·x). I minimise log-loss between predicted recall and actual outcome (solved without hints = 1), with L2 regularisation, using L-BFGS and a gradient I derived by chain rule: dL/dp · dp/da · da/dz. I checked it against a numerical gradient.

**5. Why a time-based split and not a random one?**
A random split puts future attempts in training, so the model would "know" how well I did later. That leaks information and inflates scores. In real use you only ever predict the future from the past.

**6. Why compare against baselines?**
A number like "AUC 0.82" means nothing alone. HLR beats a fixed forgetting curve (0.72) and logistic regression on the same features (0.76). That shows the *structure* of the model (exponential decay with a learned half-life) helps.

**7. Why both AUC and log-loss?**
AUC only checks ranking. The scheduler uses the actual probability ("review when recall < 80%"), so the probabilities must be calibrated. Log-loss, Brier and the calibration plot check that.

**8. What are guess and slip?**
From Bayesian Knowledge Tracing. Without them, the model predicted 100% recall right after practice and was heavily penalised every time I slipped.

**9. Weakness of your evaluation?**
The demo data is simulated, and the simulator itself uses exponential decay, which favours HLR. The real test is my own log. I averaged over 10 simulated learners because one ~50-review test set is noisy.

**10. How is this different from Anki?**
Anki schedules individual cards. This works at the *topic* level, uses a **prerequisite graph** (fix recursion before DP), adapts problem difficulty to predicted recall, and measures overconfidence with the diagnostic.

**11. What would you do next?**
Train on my real Codeforces/LeetCode history, compare with FSRS, add per-topic offsets, and add LLM recap cards for faded topics.

**12. How does the LeetCode import work, and what are its limits?**
It calls the same internal endpoints the LeetCode site uses. All submissions on one problem on one day become one attempt. Accepted = solved, and 3+ wrong submissions first = struggled. The topic comes from LeetCode's tags (the most specific one). Limits: there's no official API so it can break, the tags are noisy, and LeetCode can't tell whether you looked at the editorial. That's why the diagnostic tab exists as a second signal.

**13. Why model topics and not individual problems?**
People rarely re-solve the same problem, so per-problem data would be almost empty. A topic gets reviewed every time you solve *any* problem in it.

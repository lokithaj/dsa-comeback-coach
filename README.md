# 🧠 DSA Comeback Coach

**A forgetting-aware revision system for DSA. Connect your LeetCode account and it reads your submission history, predicts which topics you have actually forgotten, and tells you which problems to practise again.**

## The problem

Exams, projects and classes force breaks from DSA practice. Coming back is hard for two reasons:

1. **You don't know what you've forgotten.** Some topics survive a 3-week break and others vanish.
2. **Familiarity lies.** Looking at "sliding window" feels familiar, but recognising a topic is not the same as being able to solve a problem with it. This is the *illusion of fluency*.

So the system should not trust how familiar a topic feels. It should **model memory from what you actually solved**.

## What it does

| Feature | How |
|---|---|
| 🔗 **LeetCode sync** | Imports your full submission history (accepted *and* wrong attempts), maps each problem to a DSA topic using LeetCode's own tags |
| 📊 **Recall overview** | Predicts, for every topic, the probability you can solve a problem cleanly *today* |
| 🗓️ **Activity & breaks** | Finds your breaks (7+ days without practice) automatically and shows how much each one cost you, and which topics were hit hardest |
| 🔁 **Practise again** | Your own past problems in faded topics, the ones you struggled with first |
| 🔁 **Comeback plan** | Picks the most-forgotten, most-important topics, fixes faded **prerequisites first**, and chooses problem difficulty from predicted recall |
| 🧪 **Diagnostic** | Compares how confident you *feel* with what actually happens, and flags overconfident topics |
| 📈 **Forgetting curves** | Shows memory decaying between practice sessions and recovering after each solve |
| 🧠 **Model** | Learned weights, evaluation against baselines, calibration plot |
| ⏩ **Simulate a break** | Slide time forward to see what a 1-, 3- or 8-week break would do |

## Connecting LeetCode

1. Run the app, choose **LeetCode** in the sidebar, and type your username.
2. For your **full history**, also paste your session cookie:
   log in to leetcode.com → **F12** → **Application** → **Cookies → https://leetcode.com** → copy **LEETCODE_SESSION**.
3. Press **Sync**. Later syncs only download new submissions.

Without the cookie, LeetCode only shares your last 20 accepted solutions, which isn't enough for the model.

**Privacy:** the cookie stays in memory during the sync and is never saved. Your solution code is never stored. Only titles, timestamps and verdicts are, in `data/leetcode_submissions.json`, which is git-ignored along with your log.

**How submissions become practice attempts:** all submissions on one problem on one day become one attempt.
- `solved` = there was an Accepted that day
- `struggled` (stored in the `hints` column) = 3+ wrong submissions before Accepted. LeetCode doesn't record hints, so struggling is the closest signal.
- Topic = the most specific of the problem's LeetCode tags that the app tracks (Two Sum = Array + Hash Table → **Hashing**). DP problems tagged with Matrix or String count as 2-D DP. Problems with only untracked tags (math, bit manipulation…) are skipped.

Since you rarely re-solve the *same* problem, memory is modelled per **topic**: solving any sliding-window problem counts as a review of Sliding Window.

**CLI alternative:** `LEETCODE_SESSION=... python -m src.leetcode --username you`

> LeetCode has no official API. This uses the same internal endpoints the website itself calls, so it can break if LeetCode changes them. The sync is tested offline (`python tests/test_leetcode.py`) against fake responses in LeetCode's format, not against the live site.

## The ML: Half-Life Regression

From Settles & Meeder (2016), *A Trainable Spaced Repetition Model for Language Learning*, the model behind Duolingo's review scheduling.

```
half-life   h = 2^(θ · x)                         (days)
recall      p = g + (1 − g − s) · 2^(−Δ / h)
```

- **Δ**: days since the topic was last practised
- **x**: features of your history on that topic: clean solves, failed attempts, topic level, problem difficulty
- **θ**: learned weights. Since `log2(h)` is linear in `x`, each feature **multiplies** the half-life by `2^θ`
- **g, s**: guess and slip (borrowed from Bayesian Knowledge Tracing). Even right after practice you can slip, and even on a forgotten topic you can get lucky. Without these, pure HLR was badly overconfident.
- **Label**: `1` if solved **without hints**, else `0`. Needing hints means you didn't really recall it.
- Trained by minimising **log-loss + L2** with L-BFGS, using a hand-derived gradient (checked against numerical gradients, max error ≈ 1e-10).

### Example of learned weights (demo learner)

| feature | weight | meaning |
|---|---|---|
| bias | +0.82 | base half-life ≈ 1.8 days |
| clean recalls so far | +0.62 | each clean solve multiplies half-life by **≈ 1.54×** |
| failed recalls so far | −0.33 | each failure multiplies it by **≈ 0.80×** |
| topic level 3 | −0.17 | advanced topics (DP, graphs) fade faster |

This is the **spacing effect**: every successful review makes the memory last longer, which is why Anki's intervals keep growing.

## Evaluation

**Time-based split:** train on the first 80% of reviews and test on the last 20%. A random split would let the model learn from the future.

Mean ± std over **10 simulated learners** (`python -m src.benchmark`):

| Model | AUC ↑ | Log-loss ↓ | Brier ↓ |
|---|---|---|---|
| Global average | 0.500 | 0.751 | 0.275 |
| Fixed half-life (one curve for everything) | 0.716 ± 0.09 | 1.010 | 0.281 |
| Logistic regression (same features + log Δ) | 0.759 ± 0.09 | 0.596 | 0.202 |
| **Half-Life Regression** | **0.816 ± 0.06** | **0.533** | **0.179** |

- **AUC**: how well the model ranks remembered vs forgotten reviews
- **Log-loss / Brier**: whether the probabilities are *honest*, which the scheduler depends on

### Design decisions I tested

- **Raw counts vs √counts:** Duolingo used √counts. Raw counts gave AUC 0.80 vs 0.73 here, because each clean solve multiplies memory.
- **Guess/slip terms:** they fixed overconfidence right after practice.
- **One test split is noisy** (only ~50 test reviews), so conclusions come from the multi-learner benchmark.

### ⚠️ Honest limitation

The demo data is **simulated**: a learner whose hidden memory decays exponentially, with exam breaks, per-topic aptitude, prerequisite effects, slips and guesses. Because the simulator is built on exponential forgetting, HLR has a natural advantage on it. **The real test is your own log.** The app retrains on it automatically once it has ≥ 40 reviews and shows a train/test evaluation once it has ≥ 60.

## Comeback plan algorithm

1. For every practised topic, `need = (1 − recall) × importance`
2. Take topics below the review line (recall < 0.8) in order of need
3. Before adding a topic, add any **practised prerequisite with recall < 0.6** (topic graph in `data/topics.json`)
4. Order the final list **topologically**, so foundations come first
5. If recall < 50% and you've solved problems in that topic before, **re-solve one of your own** (easiest first: retrieval practice). Otherwise pick a new problem whose difficulty follows recall: < 40% → Easy, < 75% → Medium, else Hard

## Run it

```bash
pip install -r requirements.txt
python -m src.generate_data      # demo practice log (already included)
python -m src.train              # evaluate + save model (already included)
python -m src.benchmark          # multi-learner comparison
streamlit run app.py
```

## Project structure

```
app.py                 Streamlit dashboard
src/hlr.py             Half-Life Regression (model + gradient)
src/features.py        log → training rows
src/baselines.py       global average, fixed half-life, logistic regression
src/evaluate.py        time split, metrics, calibration
src/train.py           evaluate + save model
src/benchmark.py       average over many simulated learners
src/recommend.py       topic states, comeback plan, recall curves
src/generate_data.py   simulated learner with exam breaks
src/leetcode.py        LeetCode client, tag→topic mapping, sync
tests/test_leetcode.py offline tests of the sync with a fake LeetCode
data/topics.json       21 topics + prerequisite graph
data/problems.csv      66 LeetCode problems tagged by topic & difficulty
```

## Future work

- Also import from the **Codeforces API** (official, public)
- **FSRS** (the model behind modern Anki) as a second model to compare
- Per-topic learned offsets once there's enough personal data
- LLM-generated one-page recap cards for faded topics (pattern, template, common bugs)
- Feed the diagnostic's confidence ratings into the model as a feature

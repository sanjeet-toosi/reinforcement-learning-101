# Final Exam — Capstone Defense

**Format:** Written prep + oral defense (self-administered or with a mentor).  
**Pass:** Holistic rubric — treat as pass if you are “strong” on ≥ 80% of checklist items and can defend one shipped agent end-to-end.  
**Related:** [Projects 01–04](../projects/01-gridworld-mastery/), [Module 12](../modules/12-capstone/).

This is not a multiple-choice test. You must **show an agent you trained** (Project 02, 03, or 04 recommended) and answer adversarial questions.

---

## Before the defense (written packet)

Prepare a ≤ 2-page packet (or filled [Project 04 report](../projects/04-custom-env-agent/REPORT_TEMPLATE.md)):

1. **Problem & MDP** — states, actions, reward, \(\gamma\), termination.
2. **Method** — algorithm, key equations (loss / update), hyperparameters.
3. **Evidence** — learning curve, eval mean ± std, seed(s), wall-clock.
4. **Ablation** — one controlled change and outcome.
5. **Failure modes** — at least two observed or predicted failures.

Bring code pointers (file + function names). No need to paste entire files.

---

## Oral defense prompts (closed notes)

Answer out loud. Timebox ~45–60 minutes total.

### Block 1 — Foundations (connect back)

1. Write the objective your agent approximately optimizes.
2. Is your method on-policy or off-policy? What data is legal to reuse?
3. Where does bootstrapping appear (if at all)? What is the bootstrap target?

### Block 2 — Implementation reality

4. Walk through one training step in code: data in → loss → parameter update.
5. What would you look at first if eval return collapsed overnight?
6. How do you distinguish **truncation** vs **termination** in your env loop?

### Block 3 — Evaluation honesty

7. Did you tune on the same episodes you report? How did you avoid cherry-picking?
8. What is the random baseline, and is your win statistically obvious for your seed budget?
9. Name one metric besides episodic return you monitored (loss, KL, ε, grad norm, …).

### Block 4 — Transfer & design

10. If observation were partially observable, what would you change first?
11. If actions became continuous (or discrete), which algorithm would you switch to and why?
12. What part of your pipeline is least principled (reward shaping, schedules, hacks)?

---

## Rubric

Score each item **0** (missing/wrong), **1** (partial), **2** (clear and correct).

| # | Criterion | Score (0–2) |
|---|-----------|-------------|
| 1 | MDP statement is precise | |
| 2 | Algorithm equations match the code | |
| 3 | Learning curve shows real improvement | |
| 4 | Eval protocol is sane (≥ 20–100 eps as appropriate) | |
| 5 | On/off-policy story is correct | |
| 6 | Terminal / truncation handling explained | |
| 7 | Debugging story is concrete | |
| 8 | Ablation is interpretable | |
| 9 | Failure modes are realistic | |
| 10 | Can answer “why not a simpler method?” | |

**Max:** 20. **Pass guideline:** ≥ 16 (80%) with no zero on items 2, 3, or 5.

---

## Answer key / mentor notes

<details>
<summary>What a strong defense sounds like (not verbatim answers)</summary>

- Equations match the implementation (e.g. DQN target uses target net + done mask; PPO uses `old_log_prob` + GAE bootstrap on truncations).
- Candidate admits hacks and knows the principled alternative.
- Curves are not a single lucky spike; eval is separate from training noise.
- Clear story: Gridworld tabular methods need \(P\) or full episodes; CartPole DQN needs replay + targets; Pendulum PPO needs continuous policy + stable updates.
- If using Project 04, observation adequacy (Markov property) is discussed explicitly.

**Fail patterns:** cannot write the loss; confuses SARSA/Q-learning or ratio PPO vs REINFORCE; no baseline comparison; ignores `terminated` vs `truncated`.

</details>

---

## Afterward

Map every weak rubric item to a module or project checklist. Retake the defense on a **different seed or env** once remediated — do not only memorize answers to these prompts.

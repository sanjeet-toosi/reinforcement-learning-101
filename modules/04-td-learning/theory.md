# Theory Hub — Module 04: TD Learning

This hub is your **table of contents**. Read the lessons in order. TD is the workhorse of modern RL — do not skim.

**Self-teach rule:** After each lesson, answer the “Check yourself” questions without scrolling up. If you cannot, re-read that section only. You should be able to write the TD(0), SARSA, and Q-learning updates from memory, including whether each is on- or off-policy.

---

## Mental model for the whole module

```text
Monte Carlo waits for the full return G_t
  → TD bootstraps: use r + γ V(s') instead of waiting
  → Control: replace V with Q, choose how the next action enters the target
       SARSA          → uses the action you actually took (on-policy)
       Q-learning     → uses max over actions (off-policy / optimistic)
       Expected SARSA → uses E_π[Q] (on-policy, lower variance)
```

TD methods update **every step**, learn from incomplete episodes, and are the tabular ancestors of DQN.

---

## Architecture overview

```mermaid
flowchart TB
  S["S_t"] --> A["A_t ~ π (or ε-greedy)"]
  A --> ENV["env.step"]
  ENV --> R["R_{t+1}"]
  ENV --> Sp["S_{t+1}"]
  Sp --> Ap["A_{t+1} (SARSA) or max_a (Q)"]
  R --> TD["TD target"]
  Sp --> TD
  Ap --> TD
  TD --> UPD["Q or V ← Q + α δ"]
  S --> UPD
```

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [TD(0) prediction](./theory/01_td0_prediction.md) | One-step bootstrap; \(\delta_t\); MC vs TD | 45–60 min |
| 2 | [n-step TD](./theory/02_nstep_td.md) | \(G_t^{(n)}\); continuum from TD to MC | 40–50 min |
| 3 | [SARSA](./theory/03_sarsa.md) | On-policy TD control; ε-greedy | 45–60 min |
| 4 | [Q-learning](./theory/04_q_learning.md) | Off-policy max target; greediness | 45–60 min |
| 5 | [Expected SARSA & bias–variance](./theory/05_expected_sarsa_and_bias_variance.md) | Family tree; CliffWalking intuition | 40–50 min |

---

## Master updates (commit these)

**TD(0) prediction**

\[
V(S_t) \leftarrow V(S_t) + \alpha \big[ R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \big]
\]

**SARSA (on-policy control)**

\[
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha \big[ R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t) \big]
\]

**Q-learning (off-policy control)**

\[
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha \big[ R_{t+1} + \gamma \max_a Q(S_{t+1},a) - Q(S_t,A_t) \big]
\]

| Method | Target uses | Policy learned | Online? |
|--------|-------------|----------------|---------|
| MC | Full \(G_t\) | Depends on control variant | End of episode |
| TD(0) | \(R+\gamma V(S')\) | Prediction for \(\pi\) | Every step |
| SARSA | \(R+\gamma Q(S',A')\) | Behavior ≈ target | Every step |
| Q-learning | \(R+\gamma\max_a Q(S',a)\) | Optimal \(q_*\) (approx.) | Every step |

---

## Done when

- You can implement [`labs/lab_01_td0.py`](./labs/lab_01_td0.py) and both homework agents
- You can explain, without notes: bootstrap, on- vs off-policy, why CliffWalking differs
- [Quiz](./quizzes/quiz.md) feels like review, not discovery
- Mini-project comparison matches the textbook story (safe SARSA vs cliff-edge Q)

**Next module:** [05 — Planning & Model-Based](../05-planning-and-model-based/theory.md)

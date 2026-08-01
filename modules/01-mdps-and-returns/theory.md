# Theory Hub — Module 01: MDPs & Returns

This hub is your **table of contents**. Read the lessons in order. After this module you should be able to translate a word problem into an MDP and compute returns from trajectories.

**Self-teach rule:** After each lesson, answer the “Check yourself” questions without scrolling up.

---

## Mental model for the whole module

```text
Agent observes state s
   → picks action a ~ π(·|s)
   → environment transitions s' ~ P(·|s,a), emits reward r
   → repeat

Return G_t = r_{t+1} + γ r_{t+2} + γ² r_{t+3} + …
Value  = expected return from a state / state-action (under π)
```

RL = **maximize expected return** by changing the policy (or a plan derived from values).

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [RL problem statement](./theory/01_rl_problem_statement.md) | Agent–env loop, reward hypothesis | 35–45 min |
| 2 | [MDP tuple](./theory/02_mdp_tuple.md) | \(\mathcal{S},\mathcal{A},P,R,\gamma\) fully specified | 45–60 min |
| 3 | [Episodic vs continuing](./theory/03_episodic_vs_continuing.md) | Terminals, horizons, average reward preview | 30–40 min |
| 4 | [Returns & discount](./theory/04_returns_and_discount.md) | \(G_t\), \(\gamma\), backward recursion | 45–60 min |
| 5 | [Policies & value functions](./theory/05_policies_and_value_functions.md) | \(\pi\), \(v_\pi\), \(q_\pi\), optimality preview | 45–60 min |

---

## Architecture preview

```mermaid
flowchart TB
  subgraph mdp [MDP]
    S[State S]
    A[Action A]
    P[P s' given s,a]
    R[Reward R]
  end
  pi[Policy π] --> A
  S --> pi
  A --> P
  A --> R
  P --> S
  R --> G[Return G]
  G --> V[Value vπ / qπ]
```

---

## Done when

- [`exercises/01_compute_returns.py`](./exercises/01_compute_returns.py) passes its checks
- [`labs/lab_01_gridworld_mdp.py`](./labs/lab_01_gridworld_mdp.py) exposes consistent `P` and rewards
- You can define \(v_\pi\) and \(q_\pi\) without notes
- [Quiz](./quizzes/quiz.md) feels straightforward

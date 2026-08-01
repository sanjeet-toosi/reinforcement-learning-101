# Theory Hub — Module 02: Bellman & DP

This hub is your **table of contents**. DP assumes a **known** model \(P,R\). That is unrealistic for many real problems — but it is the mathematical spine of TD and DQN targets.

**Self-teach rule:** Derive each Bellman equation once on paper before coding.

---

## Mental model for the whole module

```text
Values obey consistency: “today’s value = reward + γ × tomorrow’s value (expected)”

Prediction (fixed π):  Bellman expectation  →  policy evaluation
Control (find π*):     Bellman optimality   →  policy / value iteration
```

```text
Policy Evaluation  ↔  solve v = T^π v
Policy Improvement ↔  greedy w.r.t. q_π
Policy Iteration   ↔  evaluate → improve → repeat
Value Iteration    ↔  iterate T* until near v*
```

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [Bellman expectation](./theory/01_bellman_expectation.md) | \(v_\pi=T^\pi v_\pi\), \(q_\pi\) backup | 50–70 min |
| 2 | [Bellman optimality](./theory/02_bellman_optimality.md) | \(v_*=T^*v_*\), greedy \(\pi_*\) | 45–60 min |
| 3 | [Policy evaluation](./theory/03_policy_evaluation.md) | Iterative PE, sweeps, convergence | 45–60 min |
| 4 | [Policy improvement & iteration](./theory/04_policy_improvement_iteration.md) | GPI, PI algorithm | 50–70 min |
| 5 | [Value iteration](./theory/05_value_iteration.md) | VI, truncated PI connection | 40–55 min |

---

## Architecture preview

```mermaid
flowchart LR
  P[Known P,R] --> PE[Policy Evaluation]
  pi[π] --> PE
  PE --> v[vπ]
  v --> imp[Greedy Improvement]
  imp --> pi2[π']
  pi2 --> PE
  P --> VI[Value Iteration]
  VI --> vstar[v*]
  vstar --> pistar[π*]
```

---

## Done when

- Lab PE converges on a fixed \(\pi\)
- Homework VI and PI produce matching greedy policies on Gridworld
- [Quiz](./quizzes/quiz.md) is comfortable

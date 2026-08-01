# Theory Hub — Module 03: Monte Carlo

This hub is your **table of contents**. Monte Carlo methods learn from **sampled full returns**. They need episodic tasks (or artificial cutoffs) and do **not** use a transition model.

**Self-teach rule:** For each algorithm, write: intuition → math → pseudocode → shapes → failure modes.

---

## Mental model for the whole module

```text
DP:     known P  →  Bellman backups
MC:     sample episodes under π (or behavior) → average G_t

Prediction: estimate vπ / qπ
Control:    improve π toward π* using q̂
```

```text
Episode → compute G_t for each t → update averages for visited (s) or (s,a)
Exploration: exploring starts  OR  ε-soft policies  OR  off-policy + IS
```

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [MC prediction](./theory/01_mc_prediction.md) | Estimate \(v_\pi\) from returns | 45–60 min |
| 2 | [First vs every visit](./theory/02_first_vs_every_visit.md) | FV/EV definitions & tradeoffs | 30–40 min |
| 3 | [MC control & exploring starts](./theory/03_mc_control_exploring_starts.md) | GPI with MC \(q\) | 50–70 min |
| 4 | [Epsilon-soft policies](./theory/04_epsilon_soft_policies.md) | Practical exploration without ES | 40–50 min |
| 5 | [Importance sampling intro](./theory/05_importance_sampling_intro.md) | Off-policy MC idea | 45–60 min |

---

## Architecture preview

```mermaid
flowchart TB
  env[Episodic env] --> ep[Sample episode]
  ep --> G[Compute returns G_t]
  G --> pred[MC prediction averages]
  G --> ctrl[MC control Q updates]
  ctrl --> pi[Improve π]
  pi --> env
```

---

## Done when

- Lab FV-MC prediction runs and error vs DP shrinks with more episodes
- Homework control beats a random baseline
- [Quiz](./quizzes/quiz.md) is clear

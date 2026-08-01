# Theory Hub — Module 06: Function Approximation

This hub is your **table of contents**. Read the lessons in order. This module is the conceptual bridge to DQN.

**Self-teach rule:** After each lesson, answer the “Check yourself” questions without scrolling up. You should be able to write \(\hat{q}(s,a,w)=w^\top x(s,a)\) and the semi-gradient update, and list the deadly triad.

---

## Mental model for the whole module

```text
Tabular Q: one number per (s,a) — no generalization
     ↓
Function approx: Q̂(s,a,w) — update w, similar states share parameters
     ↓
Linear FA: Q̂ = wᵀ x(s,a)  (still interpretable)
     ↓
Deep FA: Q̂ = neural_net(s,a; θ)  (Module 07)
```

With FA you gain **generalization** and lose **guarantees**. The deadly triad is why “just slap a net on Q-learning” can diverge.

---

## Architecture overview

```mermaid
flowchart LR
  S["state s"] --> PHI["features x(s,a) or x(s)"]
  A["action a"] --> PHI
  PHI --> QHAT["Q̂(s,a,w) = wᵀx"]
  QHAT --> PI["ε-greedy policy"]
  PI --> ENV
  ENV --> TD["TD target"]
  TD --> UPD["semi-gradient: w ← w + α δ ∇_w Q̂"]
```

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [Why function approx](./theory/01_why_function_approx.md) | Scale problem; generalization | 35–45 min |
| 2 | [Linear FA](./theory/02_linear_fa.md) | Semi-gradient TD / Q-learning | 50–70 min |
| 3 | [Features & tile coding](./theory/03_features_and_tile_coding.md) | \(x(s,a)\); tiles | 45–60 min |
| 4 | [Deadly triad](./theory/04_deadly_triad.md) | Off-policy + bootstrap + FA | 40–50 min |
| 5 | [Experience replay motivation](./theory/05_experience_replay_motivation.md) | i.i.d.-ish updates; reuse | 30–40 min |

---

## Master update (linear, semi-gradient)

\[
\hat{q}(s,a,w) = w^\top x(s,a)
\]

\[
\delta = R + \gamma \max_{a'} \hat{q}(S',a',w) - \hat{q}(S,A,w)
\]

\[
w \leftarrow w + \alpha\,\delta\, x(S,A)
\]

(Treat the target as constant w.r.t. \(w\) — **semi-gradient**. Details in Lesson 2.)

---

## Done when

- [`labs/lab_01_linear_fa.py`](./labs/lab_01_linear_fa.py) and [`homework/tile_coding_sketch.py`](./homework/tile_coding_sketch.py) are filled in
- You can explain deadly triad + why replay / target nets appear in DQN
- [Quiz](./quizzes/quiz.md) feels like review

**Next module:** [07 — DQN](../07-dqn/theory.md)

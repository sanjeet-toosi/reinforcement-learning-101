# Theory Hub — Module 08: Policy Gradients

This hub is your **table of contents**. Read the lessons in order. Policy gradients flip the script from “learn \(Q\), then act greedily” to “directly optimize \(\pi_\theta\).”

**Self-teach rule:** After each lesson, answer the “Check yourself” questions without scrolling up. If you cannot, re-read that section only. You should be able to derive the REINFORCE gradient from \(J(\theta)\) on a whiteboard.

**Prerequisites:** Modules 01 (returns), 03 (MC), 06–07 (FA / nets). Comfort with \(\log\pi\) and autograd from Module 00.

---

## Mental model for the whole module

```text
Objective: maximize expected return J(θ) = E_{τ ~ π_θ}[R(τ)]
  → Env / reward are usually NOT differentiable
  → Likelihood-ratio trick: ∇J = E[ ∇log π(a|s) · return ]
  → REINFORCE: sample episodes, push up log-prob of good actions
  → High variance → subtract baseline b(s)
  → Optional: add entropy bonus so π does not collapse too early
```

You are optimizing a **stochastic policy** by sampling trajectories and estimating a gradient — Monte Carlo all the way down.

---

## Architecture overview

```mermaid
flowchart TB
  S["S_t"] --> PI["π_θ(·|S_t)"]
  PI --> A["A_t ~ π_θ"]
  A --> ENV["env.step"]
  ENV --> R["R_{t+1}"]
  ENV --> Sp["S_{t+1}"]
  Sp --> PI
  R --> G["Returns G_t"]
  A --> LOG["log π_θ(A_t|S_t)"]
  G --> LOSS["loss ≈ -logπ · G"]
  LOG --> LOSS
  LOSS --> OPT["θ ← θ + α ∇̂J"]
```

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [Policy optimization objective](./theory/01_policy_optimization_objective.md) | \(J(\theta)\); trajectory probability | 40–50 min |
| 2 | [Likelihood-ratio trick](./theory/02_likelihood_ratio_trick.md) | Score function; why env grads vanish | 45–60 min |
| 3 | [REINFORCE](./theory/03_reinforce.md) | Episode MC policy gradient | 50–70 min |
| 4 | [Baselines & variance](./theory/04_baselines_and_variance.md) | Unbiased \(b(s)\); when variance drops | 45–60 min |
| 5 | [Entropy bonus](./theory/05_entropy_bonus.md) | Soft exploration term | 30–40 min |

---

## Master equation (commit this)

\[
\boxed{\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\Big[\sum_t \nabla_\theta \log \pi_\theta(A_t \mid S_t)\, G_t\Big]}
\]

With baseline:

\[
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\Big[\sum_t \nabla_\theta \log \pi_\theta(A_t \mid S_t)\, \big(G_t - b(S_t)\big)\Big]
\]

---

## Done when

- You can implement [`labs/lab_01_reinforce.py`](./labs/lab_01_reinforce.py) and [`homework/reinforce_baseline.py`](./homework/reinforce_baseline.py)
- You can explain, without notes: likelihood ratio, why baseline is unbiased, entropy’s role
- [Quiz](./quizzes/quiz.md) feels like review, not discovery
- Mini-project ablation shows baseline/entropy effects on learning curves

**Next module:** [09 — Actor–Critic](../09-actor-critic/theory.md)

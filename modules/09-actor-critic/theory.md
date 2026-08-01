# Theory Hub — Module 09: Actor–Critic

This hub is your **table of contents**. Actor–critic is REINFORCE grown up: a learned value function estimates advantage online so you do not wait for full-episode returns alone.

**Self-teach rule:** After each lesson, answer the “Check yourself” questions without scrolling up. You should be able to explain why \(A(s,a)=Q(s,a)-V(s)\) is a valid baseline rewrite and how TD advantage bootstraps.

**Prerequisites:** Module 08 (REINFORCE + baselines). Module 04 (TD) for bootstrapping intuition.

---

## Mental model for the whole module

```text
REINFORCE:  ∇J ≈ ∇logπ · G_t          (high variance, unbiased MC)
  → Baseline: ∇logπ · (G_t − b(s))
  → Critic:   b(s) ≈ V_w(s)  (learned)
  → Advantage: Â ≈ δ = r + γ V(s') − V(s)   (lower variance, some bias)
  → Actor updates π_θ; critic updates V_w; optionally share a trunk
```

**Actor** = policy. **Critic** = value (or Q). Training them together is powerful and fragile.

---

## Architecture overview

```mermaid
flowchart TB
  S["S_t"] --> ACTOR["Actor π_θ"]
  S --> CRITIC["Critic V_w"]
  ACTOR --> A["A_t"]
  A --> ENV["env.step"]
  ENV --> R["R"]
  ENV --> Sp["S'"]
  Sp --> CRITIC
  CRITIC --> ADV["Advantage Â"]
  R --> ADV
  ADV --> PL["Policy loss −logπ Â"]
  CRITIC --> VL["Value loss (target − V)²"]
  PL --> OPT["Optimizer(s)"]
  VL --> OPT
```

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [Critic as baseline](./theory/01_critic_as_baseline.md) | \(V_w\) replaces \(b(s)\) | 40–50 min |
| 2 | [Advantage functions](./theory/02_advantage_functions.md) | \(A^\pi\); TD / n-step | 45–60 min |
| 3 | [A2C-style training](./theory/03_a2c_style_training.md) | Joint losses; sync vs async story | 50–70 min |
| 4 | [Joint learning pitfalls](./theory/04_joint_learning_pitfalls.md) | Diagnostics before blaming the env | 40–50 min |

---

## Master losses (A2C-style)

\[
\mathcal{L}_{\pi} = -\mathbb{E}\big[\log\pi_\theta(A|S)\,\hat{A}\big]
\quad\text{(optionally} -\beta\,\mathcal{H}(\pi)\text{)}
\]

\[
\mathcal{L}_{V} = \mathbb{E}\big[\big(\hat{R} - V_w(S)\big)^2\big]
\]

Total (signs depend on maximize vs minimize convention — be consistent in code).

---

## Done when

- You can implement [`labs/lab_01_a2c.py`](./labs/lab_01_a2c.py) and [`homework/actor_critic_cartpole.py`](./homework/actor_critic_cartpole.py)
- You can explain advantage vs return, and one joint-learning failure mode
- [Quiz](./quizzes/quiz.md) feels like review

**Next module:** [10 — PPO](../10-ppo/theory.md)

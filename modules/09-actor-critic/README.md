# Module 09 — Actor–Critic

**Goal:** Replace the Monte Carlo return in the policy gradient with a learned critic — advantage actor–critic / A2C-style training.

**Outcomes**
- See the critic as a state-dependent baseline that also bootstraps
- Define \(A^\pi(s,a)\), TD advantage, and n-step advantage
- Implement a joint actor–critic loop (A2C-style) on CartPole
- Recognize joint-learning pitfalls: moving targets, scale mismatch, premature entropy collapse

**Estimated time:** 8–12 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** (TOC / navigator) |
| [theory/01_critic_as_baseline.md](./theory/01_critic_as_baseline.md) | From baseline to value critic |
| [theory/02_advantage_functions.md](./theory/02_advantage_functions.md) | \(A^\pi\); TD / n-step estimators |
| [theory/03_a2c_style_training.md](./theory/03_a2c_style_training.md) | Joint actor–critic loop |
| [theory/04_joint_learning_pitfalls.md](./theory/04_joint_learning_pitfalls.md) | Failure modes & diagnostics |
| [labs/lab_01_a2c.py](./labs/lab_01_a2c.py) | Advantage actor–critic stub |
| [homework/actor_critic_cartpole.py](./homework/actor_critic_cartpole.py) | Full CartPole AC training |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [Critic as baseline](./theory/01_critic_as_baseline.md)

## Pass criteria
- Lab computes advantages and updates actor + critic without NaNs
- Homework reaches stable CartPole solve with a shared or separate MLP
- You can write the A2C-style losses (policy, value, entropy) from memory
- Quiz answered without confusing \(V\), \(Q\), and \(A\)

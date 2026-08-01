# Module 08 — Policy Gradients

**Goal:** Derive and implement policy-gradient methods from the objective through REINFORCE, baselines, and entropy bonuses — without value-based bootstrapping yet.

**Outcomes**
- State the policy optimization objective \(J(\theta)\) and differentiate through trajectories
- Apply the likelihood-ratio (score-function) trick and recognize when the environment is non-differentiable
- Implement vanilla REINFORCE on CartPole
- Reduce variance with a baseline; explain why a state-dependent baseline stays unbiased
- Add an entropy bonus and know what it does (and does not) guarantee

**Estimated time:** 8–12 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** (TOC / navigator) |
| [theory/01_policy_optimization_objective.md](./theory/01_policy_optimization_objective.md) | \(J(\theta)\); trajectory measure |
| [theory/02_likelihood_ratio_trick.md](./theory/02_likelihood_ratio_trick.md) | Score-function gradient |
| [theory/03_reinforce.md](./theory/03_reinforce.md) | REINFORCE algorithm |
| [theory/04_baselines_and_variance.md](./theory/04_baselines_and_variance.md) | Unbiased baselines; variance |
| [theory/05_entropy_bonus.md](./theory/05_entropy_bonus.md) | Exploration via \(\mathcal{H}(\pi)\) |
| [labs/lab_01_reinforce.py](./labs/lab_01_reinforce.py) | Vanilla REINFORCE stub |
| [homework/reinforce_baseline.py](./homework/reinforce_baseline.py) | REINFORCE + baseline |
| [mini_project/README.md](./mini_project/README.md) | Baseline / entropy ablations |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [Policy optimization objective](./theory/01_policy_optimization_objective.md)

## Pass criteria
- `lab_01_reinforce.py` trains a CartPole policy that consistently reaches ~200+ return (seed-dependent)
- Homework adds a learned or moving-average baseline and shows lower gradient variance / faster learning
- You can write \(\nabla_\theta J(\theta) = \mathbb{E}[\nabla_\theta\log\pi_\theta(a|s)\,G_t]\) from memory
- Quiz answered without looking up the likelihood-ratio identity

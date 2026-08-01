# Module 10 — PPO

**Goal:** Implement Proximal Policy Optimization — clipped surrogate, GAE advantages, and a production-minded training checklist — on continuous control (Pendulum) without MuJoCo.

**Outcomes**
- Motivate PPO from TRPO’s trust-region idea without implementing conjugate gradients
- Derive the probability-ratio surrogate and the clip operator
- Compute GAE(\(\lambda\)) correctly (including done / truncation masks)
- Ship a PPO training loop with multi-epoch minibatch updates
- Debug the classic bugs: ratio explosion, stale `old_logprob`, bad advantage norm, value-clip confusion

**Estimated time:** 12–18 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** (TOC / navigator) |
| [theory/01_from_trpo_to_ppo.md](./theory/01_from_trpo_to_ppo.md) | Trust region → clip |
| [theory/02_surrogate_objective.md](./theory/02_surrogate_objective.md) | Importance-sampled surrogate |
| [theory/03_clipping_math.md](./theory/03_clipping_math.md) | \(\mathrm{clip}(r,1-\varepsilon,1+\varepsilon)\) |
| [theory/04_gae.md](./theory/04_gae.md) | Generalized Advantage Estimation |
| [theory/05_ppo_training_checklist.md](./theory/05_ppo_training_checklist.md) | Hyperparams & loop structure |
| [theory/06_common_ppo_bugs.md](./theory/06_common_ppo_bugs.md) | Ratio / logprob / norm / value clip |
| [labs/lab_01_gae.py](./labs/lab_01_gae.py) | GAE computation stub |
| [homework/ppo_pendulum.py](./homework/ppo_pendulum.py) | Clipped PPO on Pendulum |
| [mini_project/README.md](./mini_project/README.md) | Clip / epoch ablations |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [From TRPO to PPO](./theory/01_from_trpo_to_ppo.md)

## Pass criteria
- GAE lab matches a hand-computed short trajectory
- Homework PPO improves Pendulum return vs random (plot learning curve)
- You can write the clipped surrogate and GAE recursion from memory
- You can name and fix the four bug classes in Lesson 6

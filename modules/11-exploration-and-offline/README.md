# Module 11 — Exploration & Offline RL

**Goal:** Connect exploration strategies, optimism under uncertainty, off-policy learning, and offline RL’s distributional-shift problem — conceptually and with small demos (no MuJoCo).

**Outcomes**
- Compare ε-greedy, Boltzmann / entropy, and action noise as exploration mechanisms
- Explain optimism / uncertainty bonuses at an interview level
- Recap on- vs off-policy and when replay helps or hurts
- Diagnose distributional shift in offline RL; motivate conservative methods (CQL-style intuition)
- Run a toy offline-shift demo that fails under naive Q-learning / BC

**Estimated time:** 6–10 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** (TOC / navigator) |
| [theory/01_exploration_strategies.md](./theory/01_exploration_strategies.md) | ε-greedy, entropy, noise |
| [theory/02_optimism_and_uncertainty.md](./theory/02_optimism_and_uncertainty.md) | UCB / bonus intuition |
| [theory/03_off_policy_recap.md](./theory/03_off_policy_recap.md) | Behavior vs target; IS; replay |
| [theory/04_offline_rl_and_shift.md](./theory/04_offline_rl_and_shift.md) | Fixed dataset; OOD actions |
| [theory/05_conservative_methods_intuition.md](./theory/05_conservative_methods_intuition.md) | Why “be conservative” |
| [labs/lab_01_exploration.py](./labs/lab_01_exploration.py) | Compare exploration strategies |
| [homework/offline_shift_demo.py](./homework/offline_shift_demo.py) | Toy shift failure demo |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [Exploration strategies](./theory/01_exploration_strategies.md)

## Pass criteria
- Lab plots regret / return under at least two exploration schemes on a bandit or small MDP
- Homework shows a clear failure mode when the policy leaves the data support
- You can explain offline RL’s core risk in two sentences
- Quiz answered without confusing off-policy with offline

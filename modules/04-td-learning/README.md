# Module 04 — TD Learning

**Goal:** Master Temporal-Difference methods — the bridge from Monte Carlo to the algorithms behind SARSA, Q-learning, and (later) DQN.

**Outcomes**
- Derive TD(0) prediction and contrast it with MC (bias / variance / online updates)
- Implement n-step TD returns and see the MC↔TD spectrum
- Code on-policy SARSA and off-policy Q-learning from scratch (tabular)
- Explain Expected SARSA and when each control method is safer
- Reproduce the CliffWalking SARSA-vs-Q-learning behavioral difference

**Estimated time:** 8–12 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** (TOC / navigator) |
| [theory/01_td0_prediction.md](./theory/01_td0_prediction.md) | TD(0) prediction; bootstrapping |
| [theory/02_nstep_td.md](./theory/02_nstep_td.md) | n-step returns; MC–TD continuum |
| [theory/03_sarsa.md](./theory/03_sarsa.md) | On-policy TD control |
| [theory/04_q_learning.md](./theory/04_q_learning.md) | Off-policy TD control |
| [theory/05_expected_sarsa_and_bias_variance.md](./theory/05_expected_sarsa_and_bias_variance.md) | Expected SARSA; bias–variance tradeoffs |
| [labs/lab_01_td0.py](./labs/lab_01_td0.py) | TD(0) prediction stub |
| [homework/sarsa.py](./homework/sarsa.py) | Tabular SARSA |
| [homework/q_learning.py](./homework/q_learning.py) | Tabular Q-learning |
| [mini_project/README.md](./mini_project/README.md) | CliffWalking: SARSA vs Q-learning |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [TD(0) prediction](./theory/01_td0_prediction.md)

## Pass criteria
- `lab_01_td0.py` evaluates a fixed policy on a small MDP and matches iterative DP within tolerance
- SARSA and Q-learning homework stubs run on Gymnasium `CliffWalking-v0` (or a tiny gridworld)
- You can write TD(0), SARSA, and Q-learning update rules from memory
- Mini-project plots show SARSA’s safer path vs Q-learning’s cliff-edge greed
- Quiz answered without looking up on- vs off-policy definitions

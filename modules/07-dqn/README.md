# Module 07 — DQN

**Goal:** Implement a working Deep Q-Network on CartPole — Q-learning + neural FA + **replay buffer** + **target network** — and know the bugs that make DQN silently fail.

**Outcomes**
- Derive DQN as neural, replayed, target-stabilized Q-learning
- Implement a circular replay buffer and periodic target sync
- Write the TD loss with correct `detach` / `done` masking
- Train CartPole-v1 to a competent policy
- Ablate replay / target net and interpret the damage

**Estimated time:** 10–14 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** (TOC / navigator) |
| [theory/01_from_qlearning_to_dqn.md](./theory/01_from_qlearning_to_dqn.md) | Tabular → deep bridge |
| [theory/02_replay_buffer.md](./theory/02_replay_buffer.md) | Buffer mechanics |
| [theory/03_target_network.md](./theory/03_target_network.md) | \(\theta^-\) sync |
| [theory/04_dqn_loss_math.md](./theory/04_dqn_loss_math.md) | Loss, detach, masks |
| [theory/05_training_loop_cartpole.md](./theory/05_training_loop_cartpole.md) | Full CartPole loop |
| [theory/06_common_dqn_bugs.md](./theory/06_common_dqn_bugs.md) | Debug checklist |
| [labs/lab_01_replay_buffer.py](./labs/lab_01_replay_buffer.py) | Replay buffer stub |
| [homework/dqn_cartpole.py](./homework/dqn_cartpole.py) | Full DQN stub |
| [mini_project/README.md](./mini_project/README.md) | Ablate target / replay |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [From Q-learning to DQN](./theory/01_from_qlearning_to_dqn.md)

## Pass criteria
- Replay lab passes basic add/sample shape tests you write
- CartPole DQN reaches average return ≳ 200 over a window (env solved threshold is 500 max; aim for strong / solved depending on training time)
- You can explain target net + replay without hand-waving
- Ablation shows at least one stabilizer is load-bearing
- Quiz names common bugs (γ misuse, target never synced, reward scale)

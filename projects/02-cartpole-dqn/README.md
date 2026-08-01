# Project 02 — CartPole DQN

**Outcome:** Train a stable Deep Q-Network on Gymnasium `CartPole-v1` with replay buffer + target network, and demonstrate solve-level performance with training curves.

Stack: **PyTorch + Gymnasium**. No Atari / MuJoCo required.

---

## Goals

1. Implement DQN end-to-end: Q-network, replay buffer, target network, ε-greedy.
2. Train on `CartPole-v1` until the env is **solved**.
3. Log and plot episode returns (and optionally loss / ε).
4. Evaluate a frozen checkpoint over ≥ 100 episodes without exploration noise.

---

## Required module

| Module | Why |
|--------|-----|
| [07 — DQN](../../modules/07-dqn/) | Replay, target net, DQN loss, CartPole training loop |

Helpful priors: [06 — Function approximation](../../modules/06-function-approximation/) (deadly triad motivation for replay + targets).

---

## Success criteria

**Solved** means:

> Average reward **≥ 475** over **100 consecutive evaluation episodes** (Gymnasium CartPole-v1 solve threshold is commonly cited as 475 over 100 episodes; treat that as your bar).

Also required:

- [ ] Training curve of episode return vs episode (or env steps) saved and readable
- [ ] Target network and replay buffer are actually used (not a one-step online Q-net with no target)
- [ ] Evaluation script loads a checkpoint and reports mean ± std return
- [ ] You can explain why the target network reduces non-stationarity in the bootstrap target

---

## Deliverables

| File | Role |
|------|------|
| `dqn.py` | Q-network, replay buffer, DQN agent (`act`, `learn`, `soft/hard update`) |
| `train.py` | Training loop, logging, checkpoint + curve export |
| `evaluate.py` | Load checkpoint; report avg return over ≥ 100 eps |
| Training curve | e.g. `plots/returns.png` or CSV + plot |
| `CHECKLIST.md` | Sign-off |

---

## Suggested structure

```text
projects/02-cartpole-dqn/
├── README.md
├── CHECKLIST.md
├── dqn.py
├── train.py
├── evaluate.py
├── checkpoints/          # *.pt
└── plots/                # training curves
```

---

## How to work

1. Implement a small MLP Q-net (CartPole obs dim 4, actions 2).
2. Get a correct TD target: \(y = r + \gamma (1-d) \max_{a'} Q_{\theta^-}(s', a')\).
3. Train with replay; hard-update or soft-update the target on a schedule.
4. Only then chase the 475 bar — fix bugs before hyperparameter thrashing.
5. Freeze a checkpoint and prove solve with `evaluate.py`.

Stubs raise `NotImplementedError` — replace them with working code.

# Project 02 — Checklist

Required theory: [Module 07 — DQN](../../modules/07-dqn/).

## Implementation

- [ ] Q-network in PyTorch (`dqn.py`)
- [ ] Replay buffer stores `(s, a, r, s', done)` correctly
- [ ] ε-greedy action selection with a decaying (or scheduled) ε
- [ ] Target network updated (hard period or Polyak soft update)
- [ ] Loss is MSE / Huber on TD error; gradients flow only into online net

## Training & evaluation

- [ ] `train.py` logs episode returns
- [ ] Training curve saved under `plots/`
- [ ] Checkpoint saved under `checkpoints/`
- [ ] `evaluate.py`: mean return **≥ 475** over **100** episodes (greedy / low ε)
- [ ] Seed(s) reported; result reproducible within reasonable variance

## Debugging self-check

- [ ] If returns stay ~10–20: verify reward/done handling and terminal masking in target
- [ ] If loss explodes: check target update, learning rate, reward scale
- [ ] If eval ≪ train: ensure eval disables exploration and uses the same obs preprocessing

## Oral defense (be ready)

1. Write the DQN loss and name each term.
2. Why does experience replay break the deadly triad’s correlation problem (partially)?
3. Hard vs soft target updates — tradeoff?

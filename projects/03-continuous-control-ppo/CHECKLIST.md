# Project 03 — Checklist

Required theory: [Module 10 — PPO](../../modules/10-ppo/) (also [08](../../modules/08-policy-gradients/), [09](../../modules/09-actor-critic/)).

## Core path — Pendulum-v1

- [ ] Continuous Gaussian (or equivalent) policy implemented
- [ ] Critic / value head trained with a sensible loss
- [ ] GAE(\(\lambda\)) advantages computed; returns/targets consistent with \(\gamma\)
- [ ] Clipped surrogate objective implemented (not plain REINFORCE)
- [ ] Multiple epochs + minibatches over each rollout batch
- [ ] `train.py` saves learning curve under `plots/`
- [ ] `evaluate.py` reports mean return for a checkpoint
- [ ] Hyperparameters documented (clip ε, λ, γ, lr, rollout length, epochs)

## Sanity metrics (recommended)

- [ ] Approx KL or clip fraction logged (detect collapse / no learning)
- [ ] Explained variance of value function tracked (optional but useful)

## Optional stretch

- [ ] HalfCheetah (or similar) attempted **only after** Pendulum works
- [ ] Compute budget and wall-clock noted honestly

## Oral defense

1. Write \(L^{CLIP}\) and explain what clipping prevents.
2. Why normalize advantages in a batch?
3. What breaks if you forget `old_log_prob` and recompute with current θ only?

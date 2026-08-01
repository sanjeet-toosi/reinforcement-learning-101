# Mini Project — Ablate Target Network & Replay

**Goal:** Prove to yourself that DQN’s stabilizers are load-bearing (or measure when CartPole lets you cheat).

**Base agent:** [`../homework/dqn_cartpole.py`](../homework/dqn_cartpole.py)

## Experiments

Keep seeds, network, γ, lr, ε schedule matched. Change **one** factor at a time:

| Run ID | Replay | Target network | Notes |
|--------|--------|----------------|-------|
| A (baseline) | Yes | Hard sync every \(C\) | Full DQN |
| B | Yes | Never sync (\(\theta^-\) stuck at init) | |
| C | Yes | Sync every step / use online for \(y\) | No lag |
| D | No (batch size-1 online stream) | Yes | Or buffer capacity = 1 |
| E (optional) | Yes | Soft update small \(\tau\) | Compare to hard sync |

## Requirements

1. Plot training return (moving average) for A–D on one figure.
2. Plot greedy eval return every \(k\) episodes for A–D.
3. Log mean \(|Q|\) or mean max\(Q(s,\cdot)\) occasionally — watch explosions.
4. Write `ablation_report.md` (~1 page):
   - Which ablations hurt most on CartPole?
   - Would you expect the same ranking on Atari? Why/why not?
   - Which bug from [`../theory/06_common_dqn_bugs.md`](../theory/06_common_dqn_bugs.md) did you personally hit while implementing?

## Deliverables

- Plots (png/svg) in this folder
- `ablation_report.md`
- Command / seed notes so runs are reproducible

## Success criteria

- Baseline A shows clear learning
- At least one of B/C/D is visibly worse or unstable (if all look equal, increase seeds / tune baseline until A is solid, then re-ablate)
- Report discusses *why*, not only *what*

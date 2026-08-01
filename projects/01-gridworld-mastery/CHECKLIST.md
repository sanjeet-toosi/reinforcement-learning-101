# Project 01 — Checklist

Mentor rule: check a box only when you can demo it cold (no notes open for the math claim).

## Environment

- [ ] Gridworld states, actions, terminals, and \(\gamma\) are documented
- [ ] `reset()` / `step()` (or equivalent) match the transition model used by DP
- [ ] Reward and terminal conventions are consistent across DP / MC / TD

## Dynamic programming — [Module 02](../../modules/02-bellman-and-dp/)

- [ ] Iterative policy evaluation implemented
- [ ] Value iteration and/or policy iteration implemented
- [ ] Bellman residual reported; converges for your \(\gamma\)
- [ ] Optimal policy printed or plotted

## Monte Carlo — [Module 03](../../modules/03-monte-carlo/)

- [ ] First-visit MC prediction matches DP \(v_\pi\) (same \(\pi\), enough episodes)
- [ ] MC control (exploring starts or ε-soft) implemented
- [ ] Visit counts / return averages are correct (no silent off-by-one)

## TD — [Module 04](../../modules/04-td-learning/)

- [ ] SARSA and/or Q-learning implemented
- [ ] Learning rate and \(\epsilon\) schedule are intentional (not cargo-cult defaults)
- [ ] Policy quality compared to DP \(\pi_*\)

## Comparison & plots

- [ ] `run_compare.py` runs without manual notebook babysitting
- [ ] Value heatmaps saved under `plots/` for DP, MC, TD
- [ ] Written note: bias/variance/sample-efficiency tradeoff in your own words (≤ 1 page)

## Self-check questions (answer before claiming done)

1. Why can Q-learning outperform the behavior policy while SARSA tracks it?
2. Why is DP not “cheating” for this project but unavailable on CartPole?
3. If MC \(V\) disagrees with DP \(v_\pi\), what do you check first?

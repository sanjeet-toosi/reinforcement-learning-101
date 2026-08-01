# Project 01 — Gridworld Mastery

**Outcome:** Implement DP, Monte Carlo, and TD agents on the same Gridworld, then compare value estimates and policies with plots.

This project is the tabular RL checkpoint. If your agents disagree on \(v_*\) / \(\pi_*\) without a clear reason (bias, visit counts, \(\epsilon\)), you are not ready for function approximation.

---

## Goals

1. Formalize a small Gridworld as an MDP (states, actions, \(P\), \(R\), \(\gamma\)).
2. Solve it with **dynamic programming** (policy evaluation + value/policy iteration).
3. Estimate values / learn a policy with **Monte Carlo** (prediction + control).
4. Learn a policy with **TD methods** (SARSA and/or Q-learning).
5. Produce value heatmaps and a short written comparison of bias, variance, and sample efficiency.

---

## Required modules

Complete these before (or while) shipping this project:

| Module | Why |
|--------|-----|
| [02 — Bellman & DP](../../modules/02-bellman-and-dp/) | Policy evaluation, value/policy iteration |
| [03 — Monte Carlo](../../modules/03-monte-carlo/) | First-visit MC prediction & control |
| [04 — TD learning](../../modules/04-td-learning/) | TD(0), SARSA, Q-learning |

Brush-up if needed: [01 — MDPs & returns](../../modules/01-mdps-and-returns/).

---

## Deliverables

| Artifact | Description |
|----------|-------------|
| `gridworld.py` | Environment + transition model (or sim API) used by all agents |
| `agents/dp_agent.py` | Policy evaluation + value and/or policy iteration |
| `agents/mc_agent.py` | First-visit MC prediction and ε-soft / exploring-starts control |
| `agents/td_agent.py` | SARSA and/or Q-learning |
| `run_compare.py` | Train/evaluate all three families; save plots under `plots/` |
| Value plots | Heatmaps of \(V(s)\) (and optionally \(Q\)) for DP vs MC vs TD |
| Short write-up | In `CHECKLIST.md` notes or a `REPORT.md`: when each method wins |

---

## Acceptance criteria

You pass when **all** of the following hold:

- [ ] DP recovers a consistent \(v_*\) / \(\pi_*\) for a fixed \(\gamma\) (check Bellman residual \(\approx 0\)).
- [ ] MC prediction converges toward DP \(v_\pi\) given enough episodes (same policy).
- [ ] At least one TD control method reaches a near-optimal policy on the Gridworld (compare to DP \(\pi_*\)).
- [ ] Plots show value functions side-by-side under the same env + \(\gamma\).
- [ ] You can explain one concrete difference (e.g., MC needs full episodes; Q-learning is off-policy; DP needs \(P\)).

---

## Suggested structure

```text
projects/01-gridworld-mastery/
├── README.md
├── CHECKLIST.md
├── gridworld.py          # env + P, R (or step + model helpers)
├── agents/
│   ├── __init__.py
│   ├── dp_agent.py
│   ├── mc_agent.py
│   └── td_agent.py
├── run_compare.py        # CLI / script to run all agents + save plots
└── plots/                # generated figures (gitignored or committed samples)
```

---

## How to work

1. Flesh out `gridworld.py` first — freeze the MDP before tuning agents.
2. Implement DP until Bellman residuals are tiny; treat DP as ground truth.
3. Implement MC prediction against a fixed policy; only then do MC control.
4. Implement TD; match hyperparameters to the env size (large \(\alpha\) can diverge visually).
5. Run `run_compare.py` and fill the checklist.

Stub files raise `NotImplementedError` — replace them with working code.

# Project 04 — Custom Env + Agent

**Outcome:** Design a small **Gymnasium** environment of your own, register or construct it cleanly, and train **any agent from this curriculum** (tabular or deep) to competent performance. Write a short report.

This is the capstone-style project for shipping: problem design → MDP choices → agent → evaluation.

---

## Goals

1. Specify a tiny but non-trivial decision problem as an MDP.
2. Implement it as a `gymnasium.Env` with correct spaces, `reset`, `step`, and termination rules.
3. Train an agent you already understand from the curriculum (DP/MC/TD, DQN, REINFORCE, A2C, or PPO — pick what fits the action space).
4. Evaluate with a clear metric and discuss failure modes.

---

## Required / related modules

| Module | Why |
|--------|-----|
| [01 — MDPs & returns](../../modules/01-mdps-and-returns/) | Formalize your problem |
| [12 — Capstone](../../modules/12-capstone/) | Eval, ablations, shipping mindset |
| Agent modules | Whichever method you choose ([02–04](../../modules/02-bellman-and-dp/), [07](../../modules/07-dqn/), [08–10](../../modules/08-policy-gradients/), …) |

---

## Constraints (keep it small)

- Prefer a **discrete** or **low-dimensional continuous** env you can train on a laptop in minutes–hours, not days.
- Observation and action spaces must be documented; reward must not be a disguised “cheat code” that makes learning trivial without stating it.
- No MuJoCo requirement. Pendulum-scale continuous control is fine if you invent a similar toy.

---

## Deliverables

| Artifact | Description |
|----------|-------------|
| `env_template.py` | Your env (rename class; keep Gymnasium API) |
| `train_agent.py` | Training entrypoint for your chosen agent |
| `REPORT_TEMPLATE.md` → filled report | Problem, MDP, method, results, ablations |
| `CHECKLIST.md` | Sign-off |
| Curves / logs | Evidence the agent improved |

---

## Acceptance criteria

- [ ] Env passes a basic API sanity check (`reset` / `step` shapes; episode termination)
- [ ] Agent is from the curriculum and matches the action space
- [ ] Learning curve shows improvement vs a random baseline
- [ ] Report completed (use `REPORT_TEMPLATE.md`)
- [ ] Someone else could re-run training from your README notes / CLI

---

## Suggested structure

```text
projects/04-custom-env-agent/
├── README.md
├── CHECKLIST.md
├── REPORT_TEMPLATE.md
├── env_template.py
├── train_agent.py
├── plots/
└── checkpoints/   # if using deep RL
```

---

## How to work

1. Write the MDP on paper (states, actions, reward intent, episode end).
2. Implement the env; unit-test weird edge cases (terminal obs, truncation vs termination).
3. Pick the simplest agent that can succeed — tabular before DQN if discrete and small.
4. Train, evaluate, ablate one hyperparameter or reward term, fill the report.

Stubs raise `NotImplementedError` — replace them with working code.

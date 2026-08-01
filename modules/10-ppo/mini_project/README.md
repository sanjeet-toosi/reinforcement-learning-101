# Mini-project — PPO Clip & Epoch Ablations

## Goal

On `Pendulum-v1`, measure how **clip ε** and **update epochs K** affect stability and final return.

## Tasks

1. Complete [`../homework/ppo_pendulum.py`](../homework/ppo_pendulum.py).
2. Sweep (fix seeds when possible):
   - \(\varepsilon \in \{0.1, 0.2, 0.3\}\)
   - \(K \in \{1, 5, 15\}\)
3. Log each run: mean return, approx KL, clip fraction.
4. Write `notes.md`:
   - When does large \(K\) hurt?
   - What does clip fraction tell you?
   - Did you hit any Lesson-6 bugs? How did you catch them?

## Deliverables

- [ ] Sweep script or clear CLI flags
- [ ] Curves / table under `mini_project/figures/` or `results.md`
- [ ] `notes.md`

## Pass bar

You can explain one failure mode (e.g. \(K\) too large → KL blows up) with evidence from your logs — not only final return.

# Mini-project — Policy Gradient Ablations

## Goal

Show, with learning curves on `CartPole-v1`, how **baseline** and **entropy bonus** change REINFORCE.

## Tasks

1. Implement (or reuse homework) REINFORCE + optional baseline + entropy coefficient.
2. Run at least three configs with the **same seeds** `{0,1,2}`:
   - A: vanilla REINFORCE
   - B: + baseline
   - C: + baseline + entropy (`entropy_coef ∈ {0.0, 0.01}`)
3. Plot mean episode return vs episode (smoothed OK).
4. Short write-up (≤1 page): which helped, which hurt, and why (link to Module 08 lessons).

## Deliverables

- [ ] Script or notebook that reproduces the curves
- [ ] Figure saved under `mini_project/figures/` (create folder)
- [ ] `notes.md` with conclusions

## Pass bar

Baseline config reaches solve (~475 eval) more reliably or with lower variance than vanilla on the same seeds; notes cite variance reduction, not vibes alone.

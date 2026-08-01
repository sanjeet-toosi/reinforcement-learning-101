# Mini-project — Monte Carlo on Blackjack-style or Gridworld

**Goal:** Ship an end-to-end MC prediction + control experiment with plots and a short writeup.

## Pick one track

### Track A — Gridworld MC (recommended if you built Module 01–02 MDP)

1. Compute \(v_\pi\) for a fixed evaluation policy with **first-visit MC**; overlay DP \(v_\pi\) as ground truth; plot \(\|V_{MC}-V_{DP}\|_\infty\) vs episodes.
2. Run ε-soft MC control; plot learning curve (mean eval return vs episodes).
3. Ablate \(\varepsilon \in \{0.01, 0.1, 0.3\}\) and \(\gamma \in \{0.9, 0.99\}\).

### Track B — Blackjack-style toy

Implement a minimal hit/stick game (or use `gymnasium.make("Blackjack-v1")`):

1. FV-MC prediction for the policy “hit until sum ≥ 20.”
2. On-policy ε-soft MC control; report average return over last 100k hands vs that baseline policy.
3. Discuss exploring starts vs ε-soft in this domain (dealer/player natural starts).

## Deliverables

- Code under this folder
- At least one plot (png or described ASCII) of learning / error curve
- `report.md` (≤1 page): bias/variance observations, one bug you hit, final numbers

## Pass bar

- FV vs last-visit confusion explicitly avoided (mention how you implemented FV)
- Control beats the baseline policy with a reproducible seed
- Clear statement of on-policy target (ε-soft optimum vs greedy eval)

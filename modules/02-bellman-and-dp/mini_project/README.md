# Mini-project — Visualize \(v_*\) on Gridworld

**Goal:** Solve a Gridworld with DP and produce a clear visualization of the optimal value function and policy.

## Tasks

1. Build (or reuse) a Gridworld MDP with \(P,R\) — include at least one interesting feature (wall, cliff cell with large negative reward, or slippery transitions).
2. Compute \(v_*\) with **both** value iteration and policy iteration; assert \(\|V_{VI}-V_{PI}\|_\infty < 10^{-3}\).
3. Produce:
   - A heatmap of \(V_*\) reshaped to `(H, W)`
   - A quiver / arrow plot (or ASCII arrows) for \(\pi_*\)
4. Short `report.md`:
   - How many VI sweeps / PI outer iterations?
   - What happens to \(V_*\) if you change \(\gamma\) from 0.9 to 0.99?
   - One failure mode you hit while implementing (and the fix)

## Deliverables

- `solve_gridworld.py` (or notebook) under this folder
- Saved figure(s) or ASCII art in `report.md`
- Seeds / hyperparameters listed

## Pass bar

- VI and PI agree
- Terminal / goal cell has value ~0 (or consistent with your absorbing convention)
- Policy arrows visually point toward the goal on an open grid

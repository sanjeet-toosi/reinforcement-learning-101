# Mini-project — Episodic vs Continuing Returns

**Goal:** Feel how problem formulation changes the numbers you optimize.

## Prompt

Pick **one** of the following:

### Option A — Gridworld (recommended)

Using your Module 01 Gridworld MDP:

1. Treat the goal as terminal (episodic). Estimate \(J(\pi)=\mathbb{E}[G_0]\) for a random policy and for a hand-coded “go toward goal” policy, with \(\gamma \in \{0.9, 0.99, 1.0\}\).
2. Modify the MDP so the goal is **not** absorbing: entering the goal gives `goal_reward` then the agent is teleported to start (continuing). With \(\gamma=0.99\), estimate average discounted return from the start-state distribution over a long rollout (\(T=5000\)).
3. Write a short `report.md` (≤1 page) answering:
   - What broke or became ill-defined with \(\gamma=1\) in the continuing case?
   - Did the ranking of the two policies change with \(\gamma\)?

### Option B — CartPole

1. Evaluate random vs heuristic with \(\gamma \in \{0.9, 0.99, 1.0\}\) over ≥50 episodes.
2. Force early `truncated` at 50 steps vs default 500; explain how mean returns change and whether that change reflects a better agent.

## Deliverables

- Code under this folder (or clear imports from module labs)
- `report.md` with numbers + 3–5 sentence conclusions

## Pass bar

- Reproducible seeds
- Correct discounted return implementation (reuse `discount_cumsum`)
- Explicit statement about terminated vs truncated if using Gymnasium

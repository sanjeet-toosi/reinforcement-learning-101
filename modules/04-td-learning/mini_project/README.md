# Mini Project — CliffWalking: SARSA vs Q-learning

**Env:** Gymnasium [`CliffWalking-v0`](https://gymnasium.farama.org/environments/toy_text/cliff_walking/)

**Goal:** Reproduce the classic Sutton & Barto contrast: on-policy SARSA learns a safer path; off-policy Q-learning learns the cliff-edge optimal path.

## Requirements

1. Implement (or reuse) [`../homework/sarsa.py`](../homework/sarsa.py) and [`../homework/q_learning.py`](../homework/q_learning.py).
2. Train both agents with the **same** hyperparameters (suggested start: \(\alpha=0.5\), \(\gamma=1.0\), \(\varepsilon=0.1\), ≥500 episodes).
3. Plot **training** episodic return vs episode for both (moving average OK).
4. Extract a greedy policy from each final \(Q\) and visualize the preferred action per cell (arrow grid or printed map).
5. Write a short reflection (½–1 page) answering:
   - Why does Q-learning hug the cliff?
   - Why does SARSA stay inland while \(\varepsilon>0\)?
   - What happens to SARSA’s path if you anneal \(\varepsilon \to 0\)?

## Deliverables

- Training curves (image or notebook)
- Policy visualizations for both agents
- Reflection markdown or PDF in this folder (e.g. `reflection.md`)
- Seeded runs so a teammate can reproduce qualitatively

## Success criteria

- Plots show Q-learning with more catastrophic (very negative) training returns early/mid learning
- Greedy Q-learning path follows the cliff edge; SARSA’s greedy path is safer/inland (with \(\varepsilon>0\) training)
- Reflection correctly names on- vs off-policy as the cause

## Optional extensions

- Add Expected SARSA and overlay its curve
- Sweep \(\varepsilon \in \{0.01, 0.1, 0.3\}\) and discuss
- Compare online return vs greedy evaluation return every \(k\) episodes

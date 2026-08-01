# Exam 01 — Tabular RL (DP / MC / TD)

**Time:** 75 minutes · **Pass:** ≥ 80% · **Total:** 50 points  
**Closed book.** Related: [Modules 02–04](../modules/02-bellman-and-dp/), [Project 01](../projects/01-gridworld-mastery/).

---

## Part A — Math (20 points)

### A1. Returns (4 pts)

For rewards \(R_1, R_2, R_3 = 2, -1, 3\) and \(\gamma = 0.9\), compute the discounted return \(G_0\) for an episode that ends at \(t=3\).

### A2. Bellman expectation (6 pts)

For a policy \(\pi\), write the Bellman expectation equation for \(v_\pi(s)\). Then, in one sentence, state what changes in the Bellman *optimality* equation for \(v_*(s)\).

### A3. Policy evaluation contraction (5 pts)

Why does iterative policy evaluation converge for \(\gamma < 1\)? Name the key property (one phrase is enough) and state the maximumnorm contraction factor.

### A4. TD target (5 pts)

Write the TD(0) update for \(V(S_t)\). Identify which part is the **bootstrap**. Contrast in one line with the first-visit MC update for the same \(S_t\).

---

## Part B — Conceptual (15 points)

### B1. On-policy vs off-policy (5 pts)

SARSA vs Q-learning: which is on-policy? Give one sentence on how their TD targets differ.

### B2. Exploring starts (5 pts)

Why do classical Monte Carlo control proofs lean on exploring starts (or ε-soft policies)? What fails if some \((s,a)\) are never visited?

### B3. When DP is unavailable (5 pts)

List two reasons you cannot run value iteration on raw CartPole the same way you do on a small Gridworld.

---

## Part C — What’s wrong with this code? (15 points)

### C1. Q-learning terminal bug (8 pts)

```python
# episodic Q-learning fragment
next_q = np.max(Q[s_next])
td_target = r + gamma * next_q
Q[s, a] += alpha * (td_target - Q[s, a])
```

Assume `done` is True when `s_next` is terminal. What is wrong? Write the corrected `td_target` line.

### C2. First-visit MC (7 pts)

```python
for t, (s, a, r) in enumerate(episode):
    G = sum(rewards[t:])          # undiscounted partial sum
    if s not in visited:
        returns[s].append(G)
        visited.add(s)
V[s] = mean(returns[s])
```

Name **two** distinct bugs/omissions relative to first-visit MC prediction with discount \(\gamma\).

---

## Answer key

<details>
<summary>Click to reveal answers (after you finish)</summary>

### A1 (4)
\(G_0 = 2 + 0.9(-1) + 0.9^2(3) = 2 - 0.9 + 0.81 = 1.91\).

### A2 (6)
\[
v_\pi(s) = \sum_a \pi(a|s)\sum_{s',r} p(s',r|s,a)\bigl[r + \gamma v_\pi(s')\bigr].
\]
Optimality replaces the expectation over \(\pi\) with a \(\max_a\) (Bellman optimality).

### A3 (5)
The Bellman expectation backup is a **contraction mapping** (Banach fixed-point) in \(\|\cdot\|_\infty\) with modulus \(\gamma\).

### A4 (5)
\(V(S_t) \leftarrow V(S_t) + \alpha\bigl[R_{t+1} + \gamma V(S_{t+1}) - V(S_t)\bigr]\).  
Bootstrap: \(\gamma V(S_{t+1})\). MC uses the full return \(G_t\) (no bootstrap from \(V\)).

### B1 (5)
SARSA is on-policy; Q-learning is off-policy. SARSA targets \(R + \gamma Q(S',A')\) with \(A'\sim\pi\); Q-learning targets \(R + \gamma \max_{a'} Q(S',a')\).

### B2 (5)
Need every state–action pair visited infinitely often for \(Q\) to identify \(q_*\). Without ES / ε-soft / sufficient exploration, suboptimal actions may never be tried → wrong \(Q\) / stuck policy.

### B3 (5)
Any two of: continuous / huge state space; unknown transition model \(P\); cannot enumerate \(S\) for full sweeps; need function approximation.

### C1 (8)
Bootstraps into terminal next state. Use  
`td_target = r + gamma * (0.0 if done else np.max(Q[s_next]))`  
(or equivalent mask).

### C2 (7)
Any two: (1) missing discount \(\gamma^k\); (2) `visited` must reset each episode and first-visit should mark on first occurrence then assign \(G_t\) computed from that time; (3) updating `V[s]` inside the loop using a running mean is OK only if careful—often the bug is not resetting `visited` per episode; (4) using undiscounted `sum(rewards[t:])` instead of backward discounted returns; (5) must use returns from time \(t\), not sum of remaining rewards without aligning first-visit correctly.

**Scoring:** A20 + B15 + C15 = 50. Pass if \(\ge 40\) points (80%).

</details>

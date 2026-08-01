# Lesson 3 — SARSA (On-Policy TD Control)

← [n-step TD](./02_nstep_td.md) · [Hub](../theory.md) · Next → [Q-learning](./04_q_learning.md)

---

## Learning objectives

- Derive SARSA from TD(0) by replacing \(V\) with \(Q\)
- Explain why the name is **S**tate–**A**ction–**R**eward–**S**tate–**A**ction
- Implement ε-greedy behavior and state that SARSA is **on-policy**
- Predict SARSA’s safer behavior near cliffs / traps

---

## Real-world example

A delivery robot that **actually** takes a random exploratory detour must evaluate that detour — not pretend it always takes the optimal shortcut. SARSA learns \(q_\pi\) for the **behavior policy** \(\pi\) (usually ε-greedy), so exploration risk is baked into the values.

---

## From \(V\) to \(Q\)

Action-value Bellman expectation:

\[
q_\pi(s,a) = \mathbb{E}_\pi\big[ R_{t+1} + \gamma q_\pi(S_{t+1}, A_{t+1}) \mid S_t=s, A_t=a \big]
\]

TD(0)-style sample backup:

\[
\boxed{Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha \big[ R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t) \big]}
\]

You need the **next action** \(A_{t+1} \sim \pi(\cdot\mid S_{t+1})\) before the update — hence the quintuple \((S,A,R,S',A')\).

```mermaid
flowchart LR
  S --> A
  A --> R
  R --> Sp["S'"]
  Sp --> Ap["A' ~ π"]
  S --> Q
  A --> Q
  R --> tgt["R + γ Q(S',A')"]
  Sp --> tgt
  Ap --> tgt
  tgt --> Q
```

---

## Algorithm (tabular SARSA)

```text
Initialize Q(s,a) arbitrarily; Q(terminal, ·) = 0

for each episode:
    S ← initial state
    A ← ε-greedy(Q, S)
    while S is not terminal:
        R, S' ← env.step(A)
        A' ← ε-greedy(Q, S')          # even if S' terminal, A' unused / Q=0
        Q(S,A) ← Q(S,A) + α [ R + γ Q(S',A') − Q(S,A) ]
        S ← S'; A ← A'
```

**On-policy:** the same \(\pi\) (ε-greedy w.r.t. current \(Q\)) generates \(A\) and \(A'\) and is what \(Q\) estimates.

---

## ε-greedy reminder

\[
\pi(a\mid s) =
\begin{cases}
1-\varepsilon + \varepsilon/|\mathcal{A}| & a = \arg\max_{a'} Q(s,a') \\
\varepsilon/|\mathcal{A}| & \text{otherwise}
\end{cases}
\]

Decay \(\varepsilon\) over training if you want a more greedy final policy — but remember: while \(\varepsilon>0\), SARSA’s \(Q\) includes exploration risk.

---

## Cliff intuition (preview of mini-project)

```text
Start on left, goal on right, cliff along the bottom.

Optimal path (ignoring slips): walk the cliff edge — shortest.
Safe path: walk farther inland — longer, avoids −100 falls.

SARSA (ε-greedy): near the edge, exploratory DOWN → disaster.
  → Q learns "edge is bad under my exploratory policy"
  → prefers inland path while ε > 0
```

---

## Where this shows up in code

| Concept | File |
|---------|------|
| Full SARSA loop | [`homework/sarsa.py`](../homework/sarsa.py) |
| Cliff comparison | [`mini_project/README.md`](../mini_project/README.md) |

```python
a = epsilon_greedy(Q, s, epsilon)
# ... env.step(a) → r, s_next, terminated, truncated, info
a_next = epsilon_greedy(Q, s_next, epsilon)
td_target = r + gamma * Q[s_next, a_next] * (0.0 if terminated else 1.0)
Q[s, a] += alpha * (td_target - Q[s, a])
s, a = s_next, a_next
```

---

## Failure modes

| Bug | Symptom |
|-----|---------|
| Sample \(A'\) from a different policy than \(A\) | Not SARSA; muddled on/off-policy |
| Use \(\max_a Q(S',a)\) | You accidentally coded Q-learning |
| Zero bootstrap on truncation | Undervalues long episodes |
| \(\varepsilon=0\) from the start | No exploration; poor coverage |
| Softmax vs ε-greedy mismatch in analysis | Theory assumes your actual \(\pi\) |

---

## Check yourself

1. Expand the acronym SARSA.
2. Is SARSA on-policy or off-policy? Why?
3. Write the SARSA TD target.
4. Why might SARSA avoid the cliff edge even if the shortest path hugs it?

<details>
<summary>Answers</summary>

1. State, Action, Reward, State, Action.  
2. On-policy: \(Q\) estimates the policy that is generating the data (ε-greedy).  
3. \(R_{t+1} + \gamma Q(S_{t+1}, A_{t+1})\).  
4. Under ε-greedy, edge states risk exploratory falls; those bad returns lower \(Q\) on the edge, so the policy prefers safer inland actions.

</details>

---

## What’s next

Q-learning keeps the behavior exploratory but targets the **greedy** continuation — off-policy control.

Next → [Q-learning](./04_q_learning.md)

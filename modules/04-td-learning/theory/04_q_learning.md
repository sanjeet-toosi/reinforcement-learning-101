# Lesson 4 — Q-Learning (Off-Policy TD Control)

← [SARSA](./03_sarsa.md) · [Hub](../theory.md) · Next → [Expected SARSA & bias–variance](./05_expected_sarsa_and_bias_variance.md)

---

## Learning objectives

- Write the Q-learning update and identify the \(\max_a\) bootstrap
- Explain **off-policy**: behavior \(\neq\) target (greedy / optimal)
- Contrast SARSA vs Q-learning on CliffWalking
- Connect tabular Q-learning to the DQN target (Module 07)

---

## Real-world example

You drive carefully (behavior), but you want the value of **“what if I always took the best known route?”** (target). Q-learning learns \(q_*\) while acting with exploration — like studying the optimal path from noisy tourist trajectories.

---

## The update

Bellman optimality backup (sample form):

\[
\boxed{Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha \big[ R_{t+1} + \gamma \max_{a} Q(S_{t+1},a) - Q(S_t,A_t) \big]}
\]

You still choose \(A_t\) with a behavior policy (ε-greedy). You do **not** need \(A_{t+1}\) for the target — only \(\max_a Q(S_{t+1},a)\).

```mermaid
flowchart LR
  S --> A["A ~ behavior (ε-greedy)"]
  A --> ENV
  ENV --> R
  ENV --> Sp
  Sp --> maxq["max_a Q(S', a)"]
  R --> tgt["R + γ max Q"]
  maxq --> tgt
  tgt --> upd["update Q(S,A)"]
```

---

## Algorithm

```text
Initialize Q(s,a); Q(terminal,·)=0

for each episode:
    S ← start
    while S not terminal:
        A ← ε-greedy(Q, S)           # behavior
        R, S' ← env.step(A)
        Q(S,A) ← Q(S,A) + α [ R + γ max_a Q(S',a) − Q(S,A) ]
        S ← S'
```

**Off-policy:** behavior is ε-greedy; the backup targets the greedy policy w.r.t. \(Q\) (approximation of \(q_*\) under standard conditions).

---

## SARSA vs Q-learning (one table)

| | SARSA | Q-learning |
|---|--------|------------|
| Target | \(R+\gamma Q(S',A')\) | \(R+\gamma\max_a Q(S',a)\) |
| On/off | On-policy | Off-policy |
| Learns | \(q_\pi\) for behavior \(\pi\) | \(\approx q_*\) |
| Cliff | Safer inland (with \(\varepsilon>0\)) | Cliff-edge greed |
| Next action needed? | Yes | No |

---

## Optimism and overestimation

\(\max_a Q(S',a)\) uses the **same** noisy \(Q\) that is being learned. Positive noise gets selected → **maximization bias** / overestimation. (Double Q-learning and Double DQN mitigate this — flag for later.)

---

## Where this shows up in code

| Concept | File |
|---------|------|
| Tabular Q-learning | [`homework/q_learning.py`](../homework/q_learning.py) |
| Neural max target | Module 07: \(r + \gamma \max_{a'} Q_{\theta^-}(s',a')\) |

```python
a = epsilon_greedy(Q, s, epsilon)
r, s_next, terminated, truncated, info = env.step(a)
best_next = np.max(Q[s_next]) if not terminated else 0.0
td_target = r + gamma * best_next
Q[s, a] += alpha * (td_target - Q[s, a])
s = s_next
```

---

## Failure modes

| Bug | Symptom |
|-----|---------|
| `max` over wrong axis / flat array | Silent wrong backups |
| Using \(Q(S',A')\) | You coded SARSA |
| Target net never updated (DQN era) | Stale / diverging loss (Module 07) |
| \(\gamma \ge 1\) in continuing tasks | Values explode |
| Reward scale huge, \(\alpha\) large | Unstable \(Q\) spikes |

---

## Check yourself

1. Write the Q-learning TD target.
2. Why is Q-learning off-policy even if you act ε-greedy?
3. Does Q-learning need \(A'\) for the update?
4. One sentence: why Q-learning walks the cliff edge on CliffWalking.

<details>
<summary>Answers</summary>

1. \(R_{t+1} + \gamma \max_a Q(S_{t+1}, a)\).  
2. Behavior explores; the bootstrap assumes greedy continuation — target policy ≠ behavior.  
3. No.  
4. It estimates optimal action-values ignoring exploration risk, so the short cliff-edge path looks best.

</details>

---

## What’s next

Expected SARSA closes the family; then we name the bias–variance patterns you will debug forever.

Next → [Expected SARSA & bias–variance](./05_expected_sarsa_and_bias_variance.md)

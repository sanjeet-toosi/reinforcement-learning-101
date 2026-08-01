# Lesson 4 — Returns & Discount

← [Episodic vs continuing](./03_episodic_vs_continuing.md) · [Hub](../theory.md) · Next → [Policies & values](./05_policies_and_value_functions.md)

---

## Learning objectives

- Define the discounted return \(G_t\)
- Derive the backward recursion \(G_t = R_{t+1} + \gamma G_{t+1}\)
- Compute \(G_t\) efficiently from a finite episode
- Explain what \(\gamma\) does to credit assignment and variance

---

## Real-world analogy

A signing bonus today beats the same bonus in ten years — **discounting**.  
In RL, \(\gamma\) encodes “how much future reward matters.” It also keeps infinite sums finite when \(0\le\gamma<1\).

---

## Definition of return

For discount factor \(\gamma \in [0,1]\),

\[
\boxed{
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots
= \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}
}
\]

For an episode ending at \(T\) (absorbing zeros afterward):

\[
G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}
\]

**Indexing discipline:** \(R_{t+1}\) is the reward obtained **after** taking \(A_t\) in \(S_t\).

```text
t:      0       1       2       3
        S0  A0  S1  A1  S2  A2  S3
              R1      R2      R3

G0 = R1 + γ R2 + γ² R3
G1 = R2 + γ R3
G2 = R3
```

---

## Backward recursion (implement this)

\[
\boxed{G_t = R_{t+1} + \gamma G_{t+1}}
\]

with \(G_T = 0\) at termination.

**Proof sketch:** expand \(G_{t+1}\) and factor.

This yields an \(O(T)\) algorithm — **never** recompute each \(G_t\) as a fresh full sum from scratch in nested loops (\(O(T^2)\)).

### Pseudocode

```text
Input: rewards r[1], r[2], …, r[T]  (length T), gamma
G ← 0
for t = T-1 … 0:            # backwards in time
    G ← r[t+1] + gamma * G
    returns[t] ← G
```

NumPy sketch (`rewards` length \(T\) as `r_1…r_T`):

```python
def discount_cumsum(rewards, gamma):
    T = len(rewards)
    out = np.zeros(T)
    g = 0.0
    for t in range(T - 1, -1, -1):
        g = rewards[t] + gamma * g
        out[t] = g
    return out
```

---

## Worked numeric example

Rewards: \(R_1=1, R_2=2, R_3=3\), \(\gamma=0.5\).

\[
\begin{align*}
G_2 &= 3 \\
G_1 &= 2 + 0.5\cdot 3 = 3.5 \\
G_0 &= 1 + 0.5\cdot 3.5 = 2.75
\end{align*}
\]

Forward check:

\[
G_0 = 1 + 0.5\cdot 2 + 0.25\cdot 3 = 1+1+0.75=2.75
\]

---

## Why discount?

| Role | Effect |
|------|--------|
| Mathematical | Convergent infinite sums if rewards bounded and \(\gamma<1\) |
| Preference | Prefer sooner reward when \(\gamma<1\) |
| Variance / credit | Smaller \(\gamma\) → shorter effective horizon \(\approx 1/(1-\gamma)\) |
| Stability | Large \(\gamma\) (e.g. 0.999) makes learning harder |

Effective horizon intuition: weights \(\gamma^k\) decay; after \(k \approx 1/(1-\gamma)\) steps, weight is \(~e^{-1}\).

```text
γ = 0.9   → horizon ~ 10
γ = 0.99  → horizon ~ 100
γ = 0.999 → horizon ~ 1000
```

---

## Undiscounted episodic return

With \(\gamma=1\):

\[
G_t = \sum_{k=t+1}^{T} R_k
\]

Common in shortest-path Gridworld with \(R=-1\) each step: maximizing \(G_0\) ≡ minimizing steps to goal.

---

## Return is random

Even for fixed \(\pi\) and \(s\), \(G_t\) is a random variable (stochastic \(P\) and \(\pi\)).  
Values are **expectations** of \(G_t\) — next lesson.

Monte Carlo methods estimate those expectations by averaging observed \(G_t\).

---

## Where this shows up in code

| Method | Uses \(G_t\)? |
|--------|----------------|
| MC prediction / control | yes — episode returns |
| REINFORCE | yes — \(G_t\) weights \(\log\pi\) |
| TD / DQN | no full \(G_t\) — bootstrap targets |
| Advantage \(G_t - v(s_t)\) | yes or n-step / GAE variants |

Exercise in this module: implement `discount_cumsum`.

---

## Failure modes / common bugs

1. **Off-by-one** — aligning `rewards[t]` with \(R_{t}\) vs \(R_{t+1}\).
2. **Forward \(O(T^2)\)** naive double loop — slow and easy to mis-index.
3. **Using \(\gamma=0.99\) but forgetting to apply it** — computing plain sums.
4. **Normalizing returns incorrectly** across a batch with different lengths / padding.
5. **Including reward after terminal** — should be zeros / stop.
6. **Discounting already-discounted returns again**.

---

## Shape table

| Array | Shape | Meaning |
|-------|-------|---------|
| `rewards` | `(T,)` | \(R_1,\ldots,R_T\) |
| `returns` | `(T,)` | \(G_0,\ldots,G_{T-1}\) |
| batch padded | `(B,T)` | careful masks |

---

## Check yourself

1. Write \(G_t\) as an infinite sum.
2. Write the one-step recursion for \(G_t\).
3. Compute \(G_0\) for rewards `[1,0,1]`, \(\gamma=0.5\).
4. What is the rough effective horizon for \(\gamma=0.99\)?

<details>
<summary>Answers</summary>

1. \(G_t=\sum_{k=0}^\infty \gamma^k R_{t+k+1}\).  
2. \(G_t=R_{t+1}+\gamma G_{t+1}\), \(G_T=0\).  
3. \(G_2=1\), \(G_1=0+0.5\cdot1=0.5\), \(G_0=1+0.5\cdot0.5=1.25\).  
4. About \(1/(1-0.99)=100\) steps.

</details>

---

## What’s next

Lesson 5 defines **policies** and **value functions** as expectations of returns.

Next → [Policies & value functions](./05_policies_and_value_functions.md)

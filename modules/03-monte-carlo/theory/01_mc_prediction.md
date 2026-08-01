# Lesson 1 — Monte Carlo Prediction

← [Theory hub](../theory.md) · Next → [First vs every visit](./02_first_vs_every_visit.md)

---

## Learning objectives

- Estimate \(v_\pi\) by averaging observed returns
- Implement the episode → returns → average pipeline
- Contrast MC with DP policy evaluation
- Know bias/variance properties of MC prediction

---

## Real-world analogy

To estimate how good a chess opening is under your style, you **play many full games** from that opening and average the final results — you do not need the “true” transition table of all chess.  
That is Monte Carlo prediction.

---

## Setup

Episodic MDP, policy \(\pi\) to evaluate (behavior = target for on-policy MC).

\[
v_\pi(s)=\mathbb{E}_\pi[G_t \mid S_t=s]
\]

**MC idea:** replace the expectation by a sample average of returns observed whenever \(s\) is visited.

---

## Algorithm — every-visit MC prediction (preview; FV in Lesson 2)

```text
Initialize: V(s) arbitrary, Returns(s) ← empty list for all s

loop forever (or for N episodes):
    Generate episode S0,A0,R1,…,ST  under π
    G ← 0
    for t = T-1 … 0:
        G ← R_{t+1} + γ G
        Append G to Returns(S_t)
        V(S_t) ← mean(Returns(S_t))
```

Incremental mean (better constant memory):

\[
V(S_t) \leftarrow V(S_t) + \frac{1}{N(S_t)}\big(G_t - V(S_t)\big)
\]

after incrementing visit count \(N(S_t)\).

---

## Math — unbiasedness

For every-visit MC with i.i.d. episodes, each return following a visit to \(s\) is an unbiased sample of \(v_\pi(s)\) **under mild conditions** (careful with overlapping visits — see Lesson 2).  
As \(N(s)\to\infty\), \(V(s)\to v_\pi(s)\) almost surely (LLN).

**Bias:** MC prediction targeting \(v_\pi\) with complete returns is typically **unbiased** (unlike TD which bootstraps).  
**Variance:** can be **high** — full-return noise, especially with \(\gamma\approx 1\) and long episodes.

---

## MC vs DP prediction

| | DP PE | MC prediction |
|--|-------|----------------|
| Needs \(P,R\)? | yes | no |
| Needs episodes? | no | yes (complete) |
| Updates | backups using model | sample \(G_t\) |
| Online during episode? | n/a | usually after episode ends |
| Bias/variance | exact (numerics) | unbiased, high variance |

```mermaid
flowchart LR
  subgraph DP
    P[P,R] --> backup[Tπ backup]
  end
  subgraph MC
    ep[Episodes] --> G[Returns] --> avg[Average]
  end
```

---

## Where this shows up in code

```python
# after an episode with states[0..T], rewards[0..T-1]
G = 0.0
for t in range(T - 1, -1, -1):
    G = rewards[t] + gamma * G
    s = states[t]
    N[s] += 1
    V[s] += (G - V[s]) / N[s]
```

| Array | Shape |
|-------|-------|
| `V` | `(n_s,)` |
| `N` | `(n_s,)` counts |
| `states` | `(T,)` or `(T+1,)` — be consistent |
| `rewards` | `(T,)` |

Lab: first-visit variant on Gridworld / Blackjack-like toy.

---

## Failure modes / common bugs

1. **Updating before the episode ends** with incomplete \(G_t\).
2. **Misaligned `states` / `rewards` lengths** — classic off-by-one.
3. **Not resetting** visit bookkeeping between runs when comparing seeds.
4. **Evaluating a different policy than the one generating data** without IS.
5. **Huge variance** mistaken for implementation bugs — plot running mean ± stderr.
6. **Terminal state value** not kept at 0.

---

## Pseudocode — incremental every-visit

```text
Input: π, γ, num_episodes
V ← 0; N ← 0
for ep = 1…num_episodes:
    episode ← rollout(π)
    G ← 0
    for t from end−1 down to 0:
        G ← R_{t+1} + γ G
        s ← S_t
        N[s] += 1
        V[s] += (G − V[s]) / N[s]
return V
```

---

## Check yourself

1. What random variable do we average to estimate \(v_\pi(s)\)?
2. Does on-policy MC prediction require \(P\)?
3. Name one advantage and one disadvantage vs DP PE.
4. Write the incremental mean update.

<details>
<summary>Answers</summary>

1. The return \(G_t\) following visits to \(s\) (under \(\pi\)).  
2. No — only samples from the environment / simulator.  
3. Advantage: model-free. Disadvantage: high variance; needs full episodes.  
4. \(V\leftarrow V+(G-V)/N\) after \(N\leftarrow N+1\).

</details>

---

## What’s next

Lesson 2 distinguishes **first-visit** and **every-visit** bookkeeping.

Next → [First vs every visit](./02_first_vs_every_visit.md)

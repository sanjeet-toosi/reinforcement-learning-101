# Lesson 2 — n-Step TD

← [TD(0) prediction](./01_td0_prediction.md) · [Hub](../theory.md) · Next → [SARSA](./03_sarsa.md)

---

## Learning objectives

- Define the n-step return \(G_t^{(n)}\)
- Place TD(0) and MC as the extremes \(n=1\) and \(n=\infty\)
- State the bias–variance tradeoff as \(n\) grows
- Sketch the n-step TD prediction algorithm

---

## Real-world example

A coach reviewing a soccer play:

- \(n=1\): grade the pass using “immediate outcome + current estimate of the new formation”
- \(n=5\): watch five touches, then bootstrap
- \(n=\infty\): wait until the goal / whistle (full MC)

Shorter windows: faster feedback, more reliance on the value table. Longer windows: more real reward signal, more noise.

---

## The n-step return

Truncate the return after \(n\) rewards, then bootstrap:

\[
G_t^{(n)} = R_{t+1} + \gamma R_{t+2} + \cdots + \gamma^{n-1} R_{t+n} + \gamma^n V(S_{t+n})
\]

Special cases:

\[
G_t^{(1)} = R_{t+1} + \gamma V(S_{t+1}) \quad\text{(TD(0) target)}
\]

\[
G_t^{(\infty)} = G_t \quad\text{(Monte Carlo return; no bootstrap if episode ends)}
\]

If the episode ends at \(T\) before \(n\) steps, drop the bootstrap and use remaining rewards only (same as MC for that trajectory).

---

## Update

\[
V(S_t) \leftarrow V(S_t) + \alpha \big[ G_t^{(n)} - V(S_t) \big]
\]

You typically wait until time \(t+n\) (or episode end) before applying the update for time \(t\).

```mermaid
flowchart LR
  subgraph window["n-step window"]
    R1["R_{t+1}"]
    R2["R_{t+2}"]
    Rn["R_{t+n}"]
  end
  Vn["γⁿ V(S_{t+n})"]
  window --> G["G_t^{(n)}"]
  Vn --> G
  G --> upd["update V(S_t)"]
```

---

## Bias–variance spectrum

```text
n = 1          n medium           n → ∞
───────────────┼───────────────────┼────────
more bias      │                   │ less bias
(less var)     │                   │ (more var)
bootstraps     │                   │ full return
hard           │                   │
```

| \(n\) small | \(n\) large |
|-------------|-------------|
| Faster online updates | Must wait longer |
| Target depends on \(V\) quality | Target closer to true \(G_t\) |
| Good when \(V\) already decent | Good when model of \(V\) is poor / early training |

There is **no universally best \(n\)** — it is a hyperparameter (later: eligibility traces / TD(\(\lambda\)) average over \(n\)).

---

## Algorithm sketch (prediction)

```text
Initialize V
for each episode:
    generate / observe rewards and states S_0, R_1, S_1, …
    T ← episode length (terminal time)
    for t = 0, 1, …, T−1:
        τ_end ← min(t+n, T)
        G ← sum_{k=t+1}^{τ_end} γ^{k-t-1} R_k
        if t+n < T:
            G ← G + γ^n V(S_{t+n})
        V(S_t) ← V(S_t) + α (G − V(S_t))
```

In code you often keep a short buffer of the last \(n\) transitions.

---

## Where this shows up in code

| Concept | Later / here |
|---------|----------------|
| One-step = `n=1` | [`lab_01_td0.py`](../labs/lab_01_td0.py) |
| Multi-step returns | Many deep RL agents (Rainbow n-step, PPO-style returns) |
| Averaging over \(n\) | TD(\(\lambda\)) / GAE (Module 10) |

```python
# conceptual n-step target from a trajectory buffer
G = 0.0
for i, r in enumerate(rewards[t : t + n]):
    G += (gamma ** i) * r
if t + n < T and not terminated_at[t + n - 1]:
    G += (gamma ** n) * V[states[t + n]]
```

---

## Failure modes

| Bug | Symptom |
|-----|---------|
| Bootstrap after true termination | Inflated returns |
| Off-by-one in the reward window | Systematic bias in \(V\) |
| Using \(n\) larger than episode | Silently becomes MC (OK if intentional) |
| Forgetting discount powers | Target scale wrong |

---

## Check yourself

1. Write \(G_t^{(2)}\) explicitly.
2. For which \(n\) is n-step TD identical to TD(0)?
3. Does increasing \(n\) usually increase or decrease variance of the target?
4. Why might a medium \(n\) beat both extremes early in training?

<details>
<summary>Answers</summary>

1. \(G_t^{(2)} = R_{t+1} + \gamma R_{t+2} + \gamma^2 V(S_{t+2})\).  
2. \(n=1\).  
3. Increase (more sampled rewards, less relative bootstrap).  
4. Enough real reward to correct a bad \(V\), but not so much trajectory noise that updates are useless.

</details>

---

## What’s next

We move from **prediction** (\(V\)) to **control** (\(Q\)): on-policy SARSA.

Next → [SARSA](./03_sarsa.md)

# Lesson 3 — REINFORCE

← [Likelihood-ratio trick](./02_likelihood_ratio_trick.md) · [Hub](../theory.md) · Next → [Baselines & variance](./04_baselines_and_variance.md)

---

## Learning objectives

- State the episodic REINFORCE update and implement it in PyTorch + Gymnasium
- Build discounted returns \(G_t\) from a trajectory
- Know REINFORCE’s bias/variance profile (unbiased, high variance)

---

## Real-world analogy

After each full day of deliveries, score every decision by **how good the rest of the day was**, then slightly increase the probability of decisions that preceded good leftovers. You only learn at end of day — classic Monte Carlo.

---

## Algorithm (episodic)

**REINFORCE** (Williams):

1. Sample \(\tau\sim\pi_\theta\)
2. For each \(t\), compute \(G_t\)
3. \(\theta \leftarrow \theta + \alpha \sum_t G_t\,\nabla_\theta\log\pi_\theta(A_t|S_t)\)

Batch over episodes and average. In deep RL, replace the explicit gradient with autograd on

\[
\mathcal{L}(\theta)=-\sum_t \log\pi_\theta(A_t|S_t)\, G_t
\]

(minimizing \(\mathcal{L}\) maximizes the surrogate).

```mermaid
flowchart TB
  R["Roll out episode"] --> RET["Compute G_t backward"]
  RET --> LOSS["L = -Σ logπ · G_t"]
  LOSS --> BW["backward / step"]
  BW --> R
```

---

## Computing returns

Given rewards \(r_1,\ldots,r_T\) stored for steps \(0\ldots T-1\):

```text
G ← 0
for t = T-1 … 0:
  G ← r_{t+1} + γ G
  G_t ← G
```

---

## Discrete policy head (CartPole)

```python
logits = policy_net(state)           # (n_actions,)
dist = Categorical(logits=logits)
action = dist.sample()
logp = dist.log_prob(action)
```

Collect lists of `logp` and rewards; after episode, tensorize returns and form loss.

---

## Pseudocode

```text
for episode = 1…M:
  states, actions, rewards ← roll out π_θ
  G_t ← discounted returns(rewards, γ)
  loss ← -mean(logπ_θ(actions|states) * G_t)
  optimizer.zero_grad(); loss.backward(); optimizer.step()
```

---

## Where this shows up in code

Lab: [`../labs/lab_01_reinforce.py`](../labs/lab_01_reinforce.py)  
Homework adds baseline: [`../homework/reinforce_baseline.py`](../homework/reinforce_baseline.py)

Typical shape discipline:

| Tensor | Shape |
|--------|-------|
| `logits` | `(T, n_a)` or per-step `(n_a,)` |
| `logp` | `(T,)` |
| `returns` | `(T,)` |
| `loss` | scalar |

---

## Properties

| Property | REINFORCE |
|----------|-----------|
| Bias (with true \(G_t\)) | Unbiased for \(\nabla J\) |
| Variance | High — needs many episodes |
| Online / bootstrap | No — waits for episode end |
| Requires critic | No |

---

## Common bugs

1. **Reward-to-go vs full return** — use \(G_t\), not \(G_0\) for every \(t\).
2. **Not resetting optimizer grads** between episodes.
3. **Using `probs` instead of `log_prob`** — unstable and wrong scale.
4. **Deterministic \(\arg\max\) at train time** — you need samples for the score function.
5. **Huge undiscounted \(G_t\) on long CartPole** — normalize returns (optional but helps) or use \(\gamma<1\).

---

## Check yourself

1. Write the REINFORCE parameter update in one line.
2. Is REINFORCE on-policy or off-policy? Why?
3. Why is loss \(-\log\pi\cdot G\) when we want to *maximize* \(J\)?

<details>
<summary>Answers</summary>

1. \(\theta\leftarrow\theta+\alpha\sum_t G_t\nabla\log\pi_\theta(A_t|S_t)\).  
2. On-policy — samples must come from the current \(\pi_\theta\).  
3. Autograd descends; the minus flips ascent on \(\mathbb{E}[\log\pi\,G]\).

</details>

---

## What’s next

Lesson 4 subtracts a baseline to fight variance without adding bias (for state-dependent \(b(s)\)).

Next → [Baselines & variance](./04_baselines_and_variance.md)

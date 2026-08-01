# Lesson 4 — Baselines & Variance

← [REINFORCE](./03_reinforce.md) · [Hub](../theory.md) · Next → [Entropy bonus](./05_entropy_bonus.md)

---

## Learning objectives

- Prove (sketch) that a state-dependent baseline \(b(s)\) does not bias the policy gradient
- Use \(G_t-b(S_t)\) (or advantage) in REINFORCE
- Choose simple baselines: moving-average return, learned \(\hat V(s)\)

---

## Real-world analogy

Grading on a curve: “you scored 90” means little alone; “you scored 20 above the class average for that exam type” is the signal. The baseline is the curve — it recenters credit without changing who truly did better *in expectation*.

---

## Unbiased baseline

Estimator with baseline:

\[
\nabla_\theta J(\theta)=\mathbb{E}\Big[\sum_t\nabla_\theta\log\pi_\theta(A_t|S_t)\,\big(G_t-b(S_t)\big)\Big]
\]

**Claim:** if \(b(s)\) does not depend on the sampled action \(A_t\), the subtracted term has expectation zero:

\[
\mathbb{E}_{a\sim\pi_\theta(\cdot|s)}\big[\nabla_\theta\log\pi_\theta(a|s)\,b(s)\big]
=b(s)\,\nabla_\theta\sum_a\pi_\theta(a|s)=b(s)\,\nabla_\theta(1)=0.
\]

So any \(b(S_t)\) measurable w.r.t. state (and \(\theta\)-dependence through a separate critic is a longer story — Module 09) keeps the PG unbiased *in the tabular score-function sense*.

Variance can drop a lot if \(b\approx\mathbb{E}[G_t|S_t]=v_\pi(S_t)\).

```mermaid
flowchart LR
  G["G_t"] --> A["G_t − b(S_t)"]
  B["b(S_t)"] --> A
  A --> PG["∇logπ · (G−b)"]
```

---

## Practical baselines

| Baseline | Pros | Cons |
|----------|------|------|
| Constant moving average of returns | Tiny, stable | Ignores state |
| Batch mean of \(G_t\) | Easy normalize | Still coarse |
| Learned \(V_w(s)\) | State-aware | Extra network / targets |

Homework: implement at least a learned or EMA baseline.

---

## Advantage preview

\[
A_t = G_t - V(S_t)
\]

is exactly “MC return minus value baseline.” Actor–critic replaces \(G_t\) with a bootstrap estimate of \(Q\) or uses TD residuals (Module 09).

---

## Where this shows up in code

```python
returns = compute_returns(rewards, gamma)          # (T,)
baseline = value_net(states).squeeze(-1)           # (T,)
adv = returns - baseline.detach()                  # don't PG through baseline here
policy_loss = -(logps * adv).mean()
value_loss = F.mse_loss(baseline, returns)         # train critic / baseline
loss = policy_loss + 0.5 * value_loss
```

Optional: normalize `adv` within the batch: `(adv - adv.mean()) / (adv.std() + 1e-8)` — helps scale, changes the estimator slightly.

---

## Pseudocode

```text
Collect episode with π_θ
G_t ← returns
b_t ← baseline(s_t)          # EMA or V_w
θ ← θ + α Σ_t ∇logπ (G_t − b_t)
Optionally fit b to G with MSE
```

---

## Check yourself

1. Why doesn’t subtracting \(b(s)\) bias the gradient (sketch)?
2. What is the “best” baseline in terms of variance among functions of \(s\) only?
3. Does normalizing advantages by batch std keep the estimator exactly unbiased?

<details>
<summary>Answers</summary>

1. \(\mathbb{E}_{a\sim\pi}[\nabla\log\pi(a|s)b(s)]=b(s)\nabla\sum_a\pi=0\).  
2. \(b(s)=v_\pi(s)=\mathbb{E}[G_t\mid S_t=s]\).  
3. Not exactly — it’s a data-dependent rescaling; used as a practical stabilizer.

</details>

---

## What’s next

Lesson 5 adds an entropy bonus so the policy does not become deterministic too early.

Next → [Entropy bonus](./05_entropy_bonus.md)

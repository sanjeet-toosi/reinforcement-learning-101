# Lesson 2 — Likelihood-Ratio Trick

← [Policy optimization objective](./01_policy_optimization_objective.md) · [Hub](../theory.md) · Next → [REINFORCE](./03_reinforce.md)

---

## Learning objectives

- Derive \(\nabla_\theta \log p_\theta(\tau)=\sum_t\nabla_\theta\log\pi_\theta(a_t|s_t)\)
- Obtain \(\nabla J=\mathbb{E}[R(\tau)\nabla\log p_\theta(\tau)]\) (score-function / likelihood-ratio gradient)
- Recognize the same identity as REINFORCE’s engine

---

## Real-world analogy

You cannot differentiate “customer happiness” w.r.t. your menu prices through the customers’ brains. But you *can* see which menus were ordered on happy nights and **increase the probability** of those menus. Likelihood ratio = “nudge probabilities of observed outcomes by how sensitive \(\log\pi\) was.”

---

## Score-function identity

For any density \(p_\theta(x)\) (under mild regularity):

\[
\nabla_\theta p_\theta(x) = p_\theta(x)\,\nabla_\theta \log p_\theta(x)
\]

because \(\nabla\log p = (\nabla p)/p\). Therefore

\[
\nabla_\theta \mathbb{E}_{x\sim p_\theta}[f(x)]
= \mathbb{E}_{x\sim p_\theta}\big[f(x)\,\nabla_\theta\log p_\theta(x)\big]
\]

when \(f\) does **not** depend on \(\theta\) (or we ignore direct dependence — rewards usually don’t).

---

## Apply to trajectories

\[
\nabla_\theta J(\theta)
= \nabla_\theta \int R(\tau)\, p_\theta(\tau)\, d\tau
= \int R(\tau)\, \nabla_\theta p_\theta(\tau)\, d\tau
= \mathbb{E}_{\tau\sim p_\theta}\big[R(\tau)\,\nabla_\theta\log p_\theta(\tau)\big]
\]

Now expand the log trajectory density:

\[
\log p_\theta(\tau)=\log p(s_0)+\sum_{t=0}^{T-1}\Big(\log\pi_\theta(a_t|s_t)+\log p(s_{t+1}|s_t,a_t)\Big)
\]

Dynamics terms do not depend on \(\theta\), so

\[
\boxed{\nabla_\theta\log p_\theta(\tau)=\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)}
\]

Hence

\[
\nabla_\theta J(\theta)=\mathbb{E}_{\pi_\theta}\Big[R(\tau)\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big]
\]

---

## Causal credit assignment form

Using \(G_t\) (future return from \(t\)) is better than the full \(R(\tau)\) for every \(t\): past rewards are not caused by \(A_t\).

\[
\nabla_\theta J(\theta)=\mathbb{E}_{\pi_\theta}\Big[\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(A_t\mid S_t)\, G_t\Big]
\]

Same expectation, usually **lower variance**. This is the form REINFORCE uses.

```mermaid
flowchart TB
  J["J(θ) = E_τ[R(τ)]"] --> LR["Likelihood ratio"]
  LR --> SCORE["E[R(τ) ∇log p_θ(τ)]"]
  SCORE --> SUM["∇log p = Σ_t ∇log π"]
  SUM --> GT["Replace R(τ) by G_t per step"]
```

---

## What about \(\nabla R\)?

If reward depended on \(\theta\) *and* you could differentiate it, there would be an extra term. In standard MDPs, \(R\) is a function of \((s,a)\) from the env — treat \(\nabla_\theta R=0\). Pathwise (reparameterization) gradients exist for some continuous stochastic nodes; classic PG uses the score function because the env is opaque.

---

## Where this shows up in code

```python
# PyTorch: maximize E[logπ · G]  ⇔  minimize  -logπ · G
logp = dist.log_prob(action)          # ∇θ log π available via autograd
loss = -(logp * G.detach()).mean()    # G is a constant w.r.t. θ
loss.backward()
```

Never differentiate through \(G\) as if it were a supervised label that depends on \(\theta\) in the graph — detach returns/advantages.

---

## Pseudocode

```text
∇̂J ← 0
for each episode τ ~ π_θ:
  for t = 0 … T-1:
    ∇̂J += ∇θ log π_θ(a_t|s_t) * G_t
∇̂J ← ∇̂J / N_episodes
```

---

## Failure modes

1. **Forgetting `.detach()` on returns** — gradients leak into nonsense paths.
2. **Using \(R(\tau)\) at every \(t\)** — valid but noisier than \(G_t\).
3. **Differentiating \(\log\pi\) of the wrong action** — must be the action actually sampled.
4. **Off-by-one in returns** — \(G_t\) must start at reward *after* \(A_t\).

---

## Check yourself

1. State the score-function identity for \(\nabla\mathbb{E}_{x\sim p_\theta}[f(x)]\).
2. Why do transition log-probs drop out of \(\nabla\log p_\theta(\tau)\)?
3. Why prefer \(G_t\) over full episode return at step \(t\)?

<details>
<summary>Answers</summary>

1. \(\mathbb{E}[f(x)\nabla_\theta\log p_\theta(x)]\) (for \(f\) independent of \(\theta\)).  
2. \(p(s'|s,a)\) does not depend on \(\theta\).  
3. Rewards before \(t\) are independent of \(A_t\); including them adds noise, not signal.

</details>

---

## What’s next

Lesson 3 packages this estimator into the REINFORCE algorithm and a CartPole training loop.

Next → [REINFORCE](./03_reinforce.md)

# Lesson 1 — Policy Optimization Objective

← [Theory hub](../theory.md) · Next → [Likelihood-ratio trick](./02_likelihood_ratio_trick.md)

---

## Learning objectives

- Write \(J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}[R(\tau)]\) and expand the trajectory distribution
- Separate what depends on \(\theta\) (the policy) from what does not (dynamics, reward)
- Contrast optimizing \(\pi_\theta\) directly with learning \(q_*\) then acting greedily

---

## Real-world analogy

You manage a delivery fleet. Routes are chosen by a randomized dispatcher \(\pi_\theta\) (sometimes explore a side street). Performance is **average completed deliveries** over many days — not one lucky day. Improving \(\theta\) means shifting the dispatcher so good days become more likely.

---

## The objective

Let a trajectory (episode) be

\[
\tau = (S_0,A_0,R_1,S_1,A_1,\ldots,S_{T-1},A_{T-1},R_T)
\]

with return (undiscounted or discounted — same story)

\[
R(\tau) = \sum_{t=0}^{T-1} \gamma^t R_{t+1},\qquad G_t=\sum_{k=t}^{T-1}\gamma^{k-t}R_{k+1}.
\]

**Policy optimization** maximizes expected return under the policy-induced trajectory measure:

\[
\boxed{J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\big[R(\tau)\big] = \int R(\tau)\, p_\theta(\tau)\, d\tau}
\]

---

## Trajectory probability

Under an MDP with transition \(p(s'|s,a)\) and initial \(p(s_0)\):

\[
p_\theta(\tau) = p(s_0)\prod_{t=0}^{T-1} \pi_\theta(a_t\mid s_t)\, p(s_{t+1}\mid s_t,a_t)
\]

**Key observation:** \(\theta\) appears **only** inside \(\pi_\theta\). Dynamics \(p\) and rewards are treated as unknown black boxes — we cannot backprop through `env.step` in general.

```mermaid
flowchart LR
  theta["θ"] --> pi["π_θ(a|s)"]
  pi --> tau["p_θ(τ)"]
  p["p(s'|s,a)"] --> tau
  tau --> J["J(θ) = E[R(τ)]"]
  R["R(τ)"] --> J
```

---

## Episodic performance as average of \(G_0\)

For episodic tasks starting from \(s_0\sim p_0\):

\[
J(\theta) = \mathbb{E}_{s_0\sim p_0}\big[v_{\pi_\theta}(s_0)\big] = \mathbb{E}_{\pi_\theta}[G_0]
\]

Continuing tasks use average reward or discounted occupancy formulations; this curriculum sticks to episodic \(J(\theta)=\mathbb{E}[G_0]\) unless noted.

---

## Why not just maximize \(Q\)?

Value-based methods learn \(q\), then set \(\pi(s)=\arg\max_a q(s,a)\). That struggles when:

| Situation | Policy gradients help because… |
|-----------|--------------------------------|
| Continuous / large actions | \(\pi_\theta\) outputs a distribution (e.g. Gaussian) directly |
| Stochastic optimal policies | Softmax / entropy-regularized \(\pi\) is natural |
| You want end-to-end \(\pi\) | Objective is literally \(J(\theta)\) |

You will still use critics (Module 09) — but as **helpers for the policy gradient**, not as the sole decision rule.

---

## Finite-horizon expansion (preview of Lesson 2)

Writing the expectation explicitly:

\[
J(\theta)=\sum_{\tau} p_\theta(\tau)\, R(\tau)
\]

Differentiating under the sum is the next lesson. Mentally: moving \(\theta\) changes how likely each \(\tau\) is; we want more probability mass on high-\(R(\tau)\) trajectories.

---

## Where this shows up in code

```python
# Conceptual — not differentiable through env
def estimate_J(policy, env, n_episodes: int) -> float:
    returns = []
    for _ in range(n_episodes):
        s, _ = env.reset()
        G, done = 0.0, False
        discount = 1.0
        while not done:
            a = policy.sample(s)          # ~ π_θ
            s, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            G += discount * r
            discount *= gamma
        returns.append(G)
    return sum(returns) / len(returns)
```

Training will **not** call `estimate_J.backward()`. It will estimate \(\nabla J\) via score functions (Lesson 2–3).

---

## Pseudocode — objective only

```text
J(θ) ≈ (1/N) Σ_{i=1}^N R(τ^{(i)})
  where τ^{(i)} ~ roll out π_θ in the env
```

---

## Check yourself

1. Where does \(\theta\) appear in \(p_\theta(\tau)\)?
2. Why can’t we usually `loss.backward()` through Gymnasium’s `env.step`?
3. Express episodic \(J(\theta)\) using \(G_0\).

<details>
<summary>Answers</summary>

1. Only in the factors \(\pi_\theta(a_t\mid s_t)\).  
2. Transitions/rewards are external; no autograd graph through the simulator.  
3. \(J(\theta)=\mathbb{E}_{\pi_\theta}[G_0]\) (for the usual episodic start-state distribution).

</details>

---

## What’s next

Lesson 2 turns \(J(\theta)\) into a gradient you *can* estimate from samples — the likelihood-ratio trick.

Next → [Likelihood-ratio trick](./02_likelihood_ratio_trick.md)

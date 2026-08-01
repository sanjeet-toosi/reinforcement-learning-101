# Lesson 2 — Surrogate Objective

← [From TRPO to PPO](./01_from_trpo_to_ppo.md) · [Hub](../theory.md) · Next → [Clipping math](./03_clipping_math.md)

---

## Learning objectives

- Define the probability ratio \(r_t(\theta)=\pi_\theta(a_t|s_t)/\pi_{\theta_{\mathrm{old}}}(a_t|s_t)\)
- Write the unclipped surrogate \(L(\theta)=\mathbb{E}[r_t(\theta)\hat A_t]\)
- Compute \(r_t\) in log-space for numerical safety

---

## Importance sampling view

Data collected under \(\pi_{\theta_{\mathrm{old}}}\). Expectation under \(\pi_\theta\):

\[
\mathbb{E}_{\pi_\theta}[f]
=\mathbb{E}_{\pi_{\theta_{\mathrm{old}}}}\Big[\frac{\pi_\theta(a|s)}{\pi_{\theta_{\mathrm{old}}}(a|s)}\,f\Big]
\]

For policy improvement surrogates (TRPO/PPO),

\[
\boxed{r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t|s_t)}}
\qquad
L^{\mathrm{IS}}(\theta)=\mathbb{E}_t\big[r_t(\theta)\,\hat A_t\big]
\]

At \(\theta=\theta_{\mathrm{old}}\), \(r_t=1\) and \(\nabla L\) matches the usual advantage PG (locally).

---

## Log-space ratio

```python
ratio = torch.exp(new_logp - old_logp)  # never π_new / π_old in float probs
```

If you stored actions and can recompute `new_logp` from the current policy, `old_logp` must be the log-prob **at collection time** under \(\theta_{\mathrm{old}}\) (detached).

```mermaid
flowchart LR
  OLD["logπ_old"] --> D["new − old"]
  NEW["logπ_θ"] --> D
  D --> R["r = exp(·)"]
  R --> S["r · Â"]
```

---

## Where this shows up in code

Rollout buffer fields: `obs, actions, old_logprobs, advantages, returns`.

```python
new_logp, entropy = actor.evaluate(obs, actions)
ratio = torch.exp(new_logp - old_logprobs)
surrogate = ratio * advantages
```

---

## Pseudocode

```text
store logπ_old(a|s) during rollout
later: r ← exp(logπ_θ(a|s) − logπ_old)
maximize mean(r * Â)   # unclipped — next lesson clips
```

---

## Check yourself

1. What is \(r_t(\theta_{\mathrm{old}})\)?
2. Why compute \(\exp(\log\pi_\theta-\log\pi_{\mathrm{old}})\) instead of dividing probabilities?
3. Must `old_logprobs` receive gradients?

<details>
<summary>Answers</summary>

1. \(1\).  
2. Stability and precision; avoids underflow in \(\pi\).  
3. No — detach / store as constants from the behavior policy.

</details>

---

## What’s next

Lesson 3 clips the ratio to keep updates proximal.

Next → [Clipping math](./03_clipping_math.md)

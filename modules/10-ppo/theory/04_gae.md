# Lesson 4 — GAE (Generalized Advantage Estimation)

← [Clipping math](./03_clipping_math.md) · [Hub](../theory.md) · Next → [PPO training checklist](./05_ppo_training_checklist.md)

---

## Learning objectives

- Define TD residual \(\delta_t\) and GAE(\(\lambda\))
- Implement the backward recursion with termination masks
- Relate \(\lambda=0\) (TD) to \(\lambda=1\) (MC-like) bias–variance tradeoff

---

## TD residual

\[
\delta_t = r_t + \gamma V(s_{t+1})(1-d_t) - V(s_t)
\]

Here \(d_t=1\) if the transition should **not** bootstrap (typically termination). Handle truncation per your env convention.

---

## GAE(\(\lambda\))

\[
\boxed{
\hat A_t^{\mathrm{GAE}(\lambda)}
= \sum_{l=0}^{T-t-1}(\gamma\lambda)^l\,\delta_{t+l}
}
\]

Backward form (efficient):

```text
A ← 0
for t = T-1 … 0:
  A ← δ_t + γ λ (1 − d_t) A
  Â_t ← A
```

Returns for the value target:

\[
\hat R_t = \hat A_t + V(s_t)
\]

```mermaid
flowchart LR
  V["V(s)"] --> D["δ_t"]
  R["r"] --> D
  Vp["V(s')"] --> D
  D --> GAE["Â GAE recursion"]
  GAE --> RET["R̂ = Â + V"]
```

---

## Bias–variance

| \(\lambda\) | Behavior |
|-------------|----------|
| 0 | \(\hat A_t=\delta_t\) — low variance, more bias |
| 1 | Sum of discounted \(\delta\) ≈ MC advantage if \(V\) consistent — higher variance |
| 0.9–0.98 | Common PPO defaults |

---

## Where this shows up in code

Lab: [`../labs/lab_01_gae.py`](../labs/lab_01_gae.py)

```python
def compute_gae(rewards, values, dones, gamma, lam):
    # values: V(s_0)..V(s_T) with bootstrap value at end
    ...
```

---

## Pseudocode

```text
append bootstrap V(s_T) (0 if terminated)
for t = T-1 … 0:
  δ_t ← r_t + γ V_{t+1} (1−d_t) − V_t
  A_t ← δ_t + γ λ (1−d_t) A_{t+1}
returns ← advantages + values[:-1]
```

---

## Check yourself

1. Write \(\delta_t\).
2. What does \(\lambda=0\) yield for \(\hat A_t\)?
3. Why multiply by \((1-d_t)\) in the recursion?

<details>
<summary>Answers</summary>

1. \(r_t+\gamma V(s_{t+1})(1-d_t)-V(s_t)\).  
2. \(\hat A_t=\delta_t\).  
3. Don’t bootstrap / carry advantage across true episode boundaries.

</details>

---

## What’s next

Lesson 5 is the engineering checklist for a full PPO loop.

Next → [PPO training checklist](./05_ppo_training_checklist.md)

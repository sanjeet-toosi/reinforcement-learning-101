# Lesson 2 — Advantage Functions

← [Critic as baseline](./01_critic_as_baseline.md) · [Hub](../theory.md) · Next → [A2C-style training](./03_a2c_style_training.md)

---

## Learning objectives

- Define \(A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)\) and interpret it
- Construct MC, TD, and n-step advantage estimators
- Relate advantages to the policy gradient theorem

---

## Definition

\[
\boxed{A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)}
\]

Meaning: how much better is action \(a\) than the average action under \(\pi\) in \(s\)?

Identity:

\[
\mathbb{E}_{a\sim\pi(\cdot|s)}[A^\pi(s,a)]=0
\]

---

## Policy gradient with advantages

\[
\nabla_\theta J(\theta)=\mathbb{E}_{\pi}\big[\nabla_\theta\log\pi_\theta(A|S)\,A^\pi(S,A)\big]
\]

(plus discounting / occupancy details as in Sutton & Barto / standard PG theorem). Any advantage estimator \(\hat A\) plugs in — bias/variance depends on the estimator.

---

## Estimators

| Estimator | Formula | Bias / variance |
|-----------|---------|-----------------|
| MC | \(\hat A_t=G_t-V(s_t)\) | Low bias, high var |
| TD(0) | \(\hat A_t=\delta_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t)\) | Bootstrap bias, lower var |
| n-step | \(G_t^{(n)}-V(s_t)\) | Spectrum between |
| GAE | Module 10 | Smooth bias–variance knob \(\lambda\) |

```mermaid
flowchart LR
  MC["MC advantage"] -->|more bootstrap| N["n-step"]
  N --> TD["TD δ"]
  N --> GAE["GAE(λ)"]
```

---

## Terminal / truncation masks

When \(s_{t+1}\) is terminal, bootstrap \(V(s_{t+1})=0\). Gymnasium separates `terminated` vs `truncated` — for bootstrapping, often:

\[
\delta_t=r_{t+1}+\gamma V(s_{t+1})(1-\mathrm{terminated}_t)-V(s_t)
\]

Truncation may still bootstrap (timeout ≠ death). Be explicit in code.

---

## Where this shows up in code

```python
# TD advantage
with torch.no_grad():
    v_next = critic(next_states)
    v_next = v_next * (1.0 - terminated.float())
    target = rewards + gamma * v_next
    adv = target - critic(states)
```

Lab / homework use these tensors in the joint loss.

---

## Pseudocode

```text
δ_t ← r_{t+1} + γ V(s_{t+1}) (1 − term_t) − V(s_t)
Â_t ← δ_t                 # 1-step
# or Â_t ← Σ_{k=0}^{n-1} γ^k r_{t+1+k} + γ^n V(s_{t+n}) − V(s_t)
```

---

## Check yourself

1. Write \(A^\pi(s,a)\) in terms of \(Q\) and \(V\).
2. Why is \(\mathbb{E}_{a\sim\pi}[A(s,a)]=0\)?
3. Does TD advantage introduce bias relative to true \(A^\pi\)?

<details>
<summary>Answers</summary>

1. \(Q^\pi(s,a)-V^\pi(s)\).  
2. \(V=\mathbb{E}_{a\sim\pi}[Q]\) by definition.  
3. Yes, unless \(V\) is exact \(v_\pi\) and you’re careful — bootstrap targets are biased when \(V\) is approximate.

</details>

---

## What’s next

Lesson 3 puts actor and critic into an A2C-style training loop.

Next → [A2C-style training](./03_a2c_style_training.md)

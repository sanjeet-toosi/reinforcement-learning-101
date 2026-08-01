# Lesson 3 — Clipping Math

← [Surrogate objective](./02_surrogate_objective.md) · [Hub](../theory.md) · Next → [GAE](./04_gae.md)

---

## Learning objectives

- Write \(L^{\mathrm{CLIP}}\) and interpret the \(\min\) as a pessimistic bound
- Explain when the clip activates for \(\hat A>0\) vs \(\hat A<0\)
- Choose \(\varepsilon\) (typically \(0.1\)–\(0.3\)) with intuition

---

## Clipped objective

\[
\boxed{
L^{\mathrm{CLIP}}(\theta)
=\mathbb{E}_t\Big[
\min\big(
r_t(\theta)\hat A_t,\;
\mathrm{clip}(r_t(\theta),1-\varepsilon,1+\varepsilon)\hat A_t
\big)
\Big]
}
\]

Maximize \(L^{\mathrm{CLIP}}\). In code, minimize \(-L^{\mathrm{CLIP}}\).

**Intuition:** take the usual IS surrogate, but if the ratio leaves \([1-\varepsilon,1+\varepsilon]\), pretend the ratio stuck at the boundary when that makes the objective *worse* (pessimistic). Large policy steps that look “too good” get no extra incentive.

---

## Case analysis

**When \(\hat A_t>0\)** (action better than average): you want to *increase* \(\pi(a|s)\), i.e. increase \(r\). Clip caps \(r\) at \(1+\varepsilon\) — no credit for becoming arbitrarily more peaked.

**When \(\hat A_t<0\)**: you want to *decrease* \(\pi(a|s)\). Clip floors \(r\) at \(1-\varepsilon\) — stops you from driving probability to 0 in one epoch.

```mermaid
flowchart TB
  A{"Â > 0?"}
  A -->|yes| UP["Encourage ↑ π"]
  UP --> C1["clip stops r > 1+ε"]
  A -->|no| DOWN["Encourage ↓ π"]
  DOWN --> C2["clip stops r < 1−ε"]
```

---

## Where this shows up in code

```python
ratio = torch.exp(new_logp - old_logp)
surr1 = ratio * adv
surr2 = torch.clamp(ratio, 1 - eps, 1 + eps) * adv
policy_loss = -torch.min(surr1, surr2).mean()
```

Also track `clip_fraction = mean(abs(ratio - 1) > eps)` — if ~1.0 always, \(\varepsilon\) too tight or LR too high / too many epochs.

---

## Total PPO loss (common)

\[
L = -L^{\mathrm{CLIP}} + c_v\,L^{V} - c_e\,\mathcal{H}
\]

Value loss: MSE(\(V_\theta(s)\), returns). Optional **value clipping** (Lesson 6) — different from policy ratio clipping.

---

## Check yourself

1. Write \(L^{\mathrm{CLIP}}\) in math.
2. If \(\hat A>0\) and \(r=2\) with \(\varepsilon=0.2\), which term does \(\min\) pick?
3. Does clipping guarantee a KL trust region?

<details>
<summary>Answers</summary>

1. \(\mathbb{E}[\min(r\hat A,\mathrm{clip}(r,1-\varepsilon,1+\varepsilon)\hat A)]\).  
2. The clipped term: \(\mathrm{clip}(2,0.8,1.2)\hat A=1.2\hat A < 2\hat A\).  
3. No — it’s a heuristic; monitor KL / clip fraction in practice.

</details>

---

## What’s next

Lesson 4 derives GAE — the usual advantage estimator inside PPO.

Next → [GAE](./04_gae.md)

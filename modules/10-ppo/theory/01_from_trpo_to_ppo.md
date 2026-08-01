# Lesson 1 — From TRPO to PPO

← [Theory hub](../theory.md) · Next → [Surrogate objective](./02_surrogate_objective.md)

---

## Learning objectives

- Motivate trust-region policy updates: don’t move \(\pi\) so far that on-policy data becomes useless
- State TRPO’s constrained idea at a high level (KL ball)
- See PPO as a first-order, clipped approximation that is easier to implement

---

## Real-world analogy

A pilot updates flight procedures using yesterday’s flight logs. If procedures change *too* much overnight, yesterday’s logs no longer describe today’s flying — the update must stay in a **trust region**. TRPO enforces that with hard KL constraints; PPO uses a softer clip heuristic.

---

## The problem with naive multi-epoch PG

On-policy PG: sample from \(\pi_{\theta_{\mathrm{old}}}\), take one gradient step.  
Temptation: reuse the batch for many Adam steps (sample efficient).  
Danger: \(\pi_\theta\) drifts; importance weights explode; updates become off-policy garbage.

TRPO (Schulman et al.):

\[
\max_\theta\; \mathcal{L}^{\mathrm{SUR}}(\theta)
\quad\mathrm{s.t.}\quad
\mathbb{E}_t\big[\mathrm{KL}\big(\pi_{\theta_{\mathrm{old}}}(\cdot|s_t)\,\|\,\pi_\theta(\cdot|s_t)\big)\big]\le\delta
\]

Solved with conjugate gradients + line search — powerful, heavy.

**PPO** keeps the surrogate, replaces the constraint with a **clipped objective** (and/or KL penalties in variants). Same spirit: *proximal* updates.

```mermaid
flowchart LR
  PG["Vanilla PG\n1 epoch"] --> REUSE["Want reuse"]
  REUSE --> TRPO["TRPO: KL constraint"]
  REUSE --> PPO["PPO: clip / penalty"]
```

---

## Two PPO variants (know the names)

| Variant | Mechanism | This curriculum |
|---------|-----------|-----------------|
| PPO-Clip | Clipped surrogate \(L^{\mathrm{CLIP}}\) | **Primary** — implement this |
| PPO-Penalty | Adaptive KL penalty coefficient | Mention only |

When people say “PPO” in industry codebases, they almost always mean **clip + GAE + multiple epochs + entropy bonus**.

---

## Where this shows up in code

You will not implement TRPO’s Fisher-vector products here. You *will*:

1. Roll out with \(\pi_{\theta_{\mathrm{old}}}\) and store `old_logprobs`, values, rewards, dones  
2. Compute advantages (GAE — Lesson 4)  
3. For \(K\) epochs, optimize the clipped surrogate w.r.t. **new** log-probs while ratios stay near 1  

```python
# Conceptual — full math in Lessons 2–3
ratio = exp(new_logp - old_logp)   # r_t(θ)
# clip(ratio, 1-ε, 1+ε) appears inside L_CLIP
```

---

## Pseudocode — conceptual

```text
for iteration = 1, 2, …:
    θ_old ← θ
    collect trajectories with π_θ_old
    compute Â_t (e.g. GAE), returns
    for epoch = 1…K:
        for minibatch in data:
            θ ← θ + α ∇_θ L_CLIP(θ)   # also value + entropy terms
    # optional: early-stop epoch loop if mean KL too large
```

---

## Failure modes preview

- Forgetting to freeze `old_logprobs` (ratio always ≈ 1 → clip never engages, or worse, wrong gradient)  
- \(K\) too large / LR too high → ratio explodes despite clip (clip helps; it is not magic)  
- Treating PPO as off-policy DQN (it is still fundamentally on-policy with limited reuse)

---

## Check yourself

1. Why is reusing on-policy data for many unconstrained steps dangerous?
2. What quantity does TRPO constrain?
3. What practical role does PPO play relative to TRPO?
4. Name the two common PPO variants.

<details>
<summary>Answers</summary>

1. \(\pi\) leaves the data distribution; IS ratios / gradient estimates become high variance or invalid.  
2. Average KL between old and new policy (trust region size \(\delta\)).  
3. Simpler first-order method approximating proximal / trust-region behavior via clipping (or KL penalty).  
4. PPO-Clip and PPO-Penalty (KL-penalized).

</details>

---

## What’s next

Lesson 2 builds the importance-sampled surrogate \(L(\theta)=\mathbb{E}[r_t(\theta)\hat A_t]\).

Next → [Surrogate objective](./02_surrogate_objective.md)

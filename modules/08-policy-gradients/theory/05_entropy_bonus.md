# Lesson 5 — Entropy Bonus

← [Baselines & variance](./04_baselines_and_variance.md) · [Hub](../theory.md)

---

## Learning objectives

- Define policy entropy \(\mathcal{H}(\pi(\cdot|s))\) and its role as an exploration regularizer
- Add \(-\beta\mathcal{H}\) or \(+\beta\mathcal{H}\) correctly given maximize vs minimize conventions
- Know limits: entropy ≠ guaranteed optimal exploration; \(\beta\) too large → forever random

---

## Real-world analogy

A restaurant that *only* serves yesterday’s best-selling dish never discovers the next hit. An entropy bonus pays you a little to keep variety on the menu — not infinitely, just enough to keep sampling alternatives.

---

## Entropy of a discrete policy

\[
\mathcal{H}\big(\pi(\cdot|s)\big)=-\sum_a\pi(a|s)\log\pi(a|s)
\]

For a Gaussian policy, closed forms exist in terms of \(\sigma\) (larger \(\sigma\) → higher entropy).

**Augmented objective:**

\[
J'(\theta)=J(\theta)+\beta\,\mathbb{E}_{s\sim\pi}\big[\mathcal{H}(\pi_\theta(\cdot|s))\big]
\]

In loss form (minimize):

\[
\mathcal{L}=\underbrace{-\mathbb{E}[\log\pi\cdot\hat{A}]}_{\text{policy}}+\underbrace{\beta\big(-\mathcal{H}\big)}_{\text{encourage entropy if }\beta>0\text{ with this sign}}
\]

Be careful: frameworks differ. PyTorch `dist.entropy()` is \(\mathcal{H}\); maximizing entropy means **subtracting** \(-\beta\cdot\mathrm{entropy}\) from a minimize-loss, i.e. `loss = pg_loss - beta * entropy.mean()`.

---

## Where this shows up in code

```python
entropy = dist.entropy().mean()
loss = policy_loss - entropy_coef * entropy + value_coef * value_loss
```

Log entropy / mean \(\pi\) entropy during training — if it crashes to 0 immediately, increase `entropy_coef` or lower LR.

```mermaid
flowchart LR
  PG["Policy gradient term"] --> L["Total loss"]
  ENT["−β H(π)"] --> L
  V["Value loss"] --> L
```

---

## Pseudocode

```text
loss_π ← -mean(logπ * Â)
loss ← loss_π - β * mean(H(π)) + c_v * loss_V
```

---

## Failure modes

1. **Sign error on entropy** — silently kills or explodes exploration.
2. **Huge \(\beta\)** — agent never exploits; return stuck near random.
3. **Tiny \(\beta\) with sharp init** — premature collapse; hard to recover (on-policy).
4. Confusing **entropy bonus** with **ε-greedy** — different mechanisms; both explore.

---

## Check yourself

1. Write \(\mathcal{H}(\pi(\cdot|s))\) for a discrete policy.
2. In a *minimize* loss, how do you *encourage* entropy with coefficient \(\beta>0\)?
3. Does maximizing entropy alone maximize return?

<details>
<summary>Answers</summary>

1. \(-\sum_a\pi(a|s)\log\pi(a|s)\).  
2. Subtract \(\beta\cdot\mathbb{E}[\mathcal{H}]\) from the loss (or add \(-\beta\mathcal{H}\)).  
3. No — it only regularizes; return comes from the PG / reward term.

</details>

---

## What’s next

Implement [`../labs/lab_01_reinforce.py`](../labs/lab_01_reinforce.py), then [`../homework/reinforce_baseline.py`](../homework/reinforce_baseline.py). Module 09 replaces MC returns with a learned critic.

**Next module hub:** [09 — Actor–Critic](../../09-actor-critic/theory.md)

# Lesson 4 — Offline RL & Distributional Shift

← [Off-policy recap](./03_off_policy_recap.md) · [Hub](../theory.md) · Next → [Conservative methods intuition](./05_conservative_methods_intuition.md)

---

## Learning objectives

- Define offline (batch) RL: fixed dataset \(\mathcal{D}\), no further env interaction during learning
- Explain **distributional shift** / OOD actions as the core failure mode
- Write why Bellman backups amplify unsupported \(Q(s,a)\) errors
- Contrast behavior cloning with offline RL goals

---

## Real-world analogy

A hospital has ten years of logged treatment decisions (what doctors did). You want a policy that *improves* outcomes. You cannot freely try experimental drugs on patients during training. That is offline RL: learn from a frozen log, deploy carefully later.

If your learned policy invents a drug never seen in the logs, your \(Q\)-estimates for that action are unconstrained fiction — and the Bellman equation will happily propagate that fiction.

---

## Setup

\[
\mathcal{D}=\{(s_i,a_i,r_i,s'_i)\}_{i=1}^{N}
\quad\text{collected once by unknown behavior }\mu
\]

Goal: learn \(\pi\) maximizing expected return **without** calling `env.step` during training (eval on the real env may be allowed only at the end, if at all).

Behavior coverage matters:

\[
\mathrm{supp}(\pi(\cdot|s)) \subseteq \mathrm{supp}(\mu(\cdot|s))
\quad\text{(idealized safety condition)}
\]

When \(\pi\) leaves support, you are querying values the data never constrained.

```mermaid
flowchart TB
  D["Dataset support of μ"] --> OK["Q fit well in-support"]
  PI["π chooses OOD a"] --> BAD["Q(s,a) arbitrary"]
  BAD --> BOOT["Bellman bootstrap spreads error"]
  BOOT --> POL["π chases fiction"]
  POL --> PI
```

---

## Why bootstrapping makes shift lethal

Tabular / FA Q-learning backup:

\[
y = r + \gamma \max_{a'} Q(s', a')
\]

If \(Q(s', a_{\mathrm{OOD}})\) is spuriously large (no data to pull it down), the \(\max\) selects it, \(y\) becomes large, and neighboring states update toward that fantasy. Online RL can correct by *trying* \(a_{\mathrm{OOD}}\) and getting a bad reward. Offline RL cannot — the error compounds silently.

Importance-sampling style estimators face the same issue: ratios \(\pi(a|s)/\mu(a|s)\) explode or are undefined when \(\mu(a|s)\approx 0\).

---

## BC vs offline RL

| Method | Goal | Failure mode |
|--------|------|--------------|
| Behavior cloning | Imitate \(\mu\) via supervised \(s\to a\) | Stays safe but cannot improve; compounding error at deploy |
| Naive offline Q-learning | Improve using rewards in \(\mathcal{D}\) | Leaves support; overestimates OOD actions |
| Conservative offline RL | Improve **while** staying near support | May be overly timid if penalty too strong |

BC is often a strong baseline when \(\mu\) is near-expert. Offline RL earns its keep when logs are suboptimal but rewards contain signal to improve *within* coverage.

---

## A minimal math picture of shift

Let \(d_\mu(s,a)\) be the discounted occupancy of the behavior. Fitted Q-iteration minimizes something like

\[
\mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\Big[\big(Q(s,a) - (r+\gamma\max_{a'}Q(s',a'))\big)^2\Big]
\]

The expectation is under \(d_\mu\), but \(\max_{a'}\) looks at **all** actions — including those with \(d_\mu(s',a')=0\). Training loss can be near zero on \(\mathcal{D}\) while \(Q\) is garbage off-support. Policy improvement then selects the garbage.

---

## Where this shows up in code

Homework: [`../homework/offline_shift_demo.py`](../homework/offline_shift_demo.py) — toy MDP/dataset where greedy Q leaves support.

```python
# Dataset only contains actions {0,1} in state s.
# Learned Q may rank action 2 highest with no data → π picks 2 → disaster at eval.
# Fix directions (Lesson 5): penalize Q on OOD actions, constrain π ≈ μ, or mask unsupported acts.
```

Also remember: “I trained DQN on a replay buffer I never refreshed” is a mild offline setting — if the buffer’s coverage is poor, you get the same pathology.

---

## Failure modes checklist

1. Claiming “offline RL” but quietly fine-tuning online  
2. Evaluating only in-support states (hides OOD collapse)  
3. Comparing to BC without reporting how far \(\pi\) drifts from \(\mu\)  
4. Huge action spaces with sparse logged actions (almost everything is OOD)

---

## Check yourself

1. What makes RL “offline”?
2. Why is OOD \(Q(s,a)\) dangerous under bootstrapping?
3. When might BC be preferable to offline RL?
4. Write one sentence connecting \(\max_{a'} Q(s',a')\) to distributional shift.

<details>
<summary>Answers</summary>

1. Learning from a fixed dataset without further environment interaction during training.  
2. Errors in unsupported actions get selected by \(\max\) / greedy improvement and become Bellman targets for other states — amplification with no corrective samples.  
3. When data is expert-quality and staying in-support matters more than reward-driven improvement.  
4. The max looks at actions the dataset may never have constrained, so the backup can target fiction.

</details>

---

## What’s next

Lesson 5 — conservative methods that penalize unsupported actions (CQL-style intuition).

Next → [Conservative methods intuition](./05_conservative_methods_intuition.md)

# Lesson 5 — Conservative Methods Intuition

← [Offline RL & shift](./04_offline_rl_and_shift.md) · [Hub](../theory.md)

---

## Learning objectives

- Motivate conservatism: prefer underestimating OOD actions to overestimating them
- Sketch CQL-style regularization at an intuition level (not full paper reproduction)
- List practical alternatives: BC regularization, advantage-weighted regression, constrain \(\pi\) to stay near \(\mu\)

---

## Core idea

Standard Bellman error fits \(Q\) on \(\mathcal{D}\) but does not stop \(Q(s,a_{\mathrm{OOD}})\) from rising. **Conservative** objectives add a penalty:

\[
\min_Q\;
\alpha\,\underbrace{\big(\mathbb{E}_{s\sim\mathcal{D},\,a\sim\pi}[Q(s,a)] - \mathbb{E}_{(s,a)\sim\mathcal{D}}[Q(s,a)]\big)}_{\text{push down π-actions relative to data actions}}
+ \text{Bellman error}
\]

(CQL family — details vary.) Net effect: \(Q\) values for actions the policy *wants* but data lacks get **pushed down**.

```mermaid
flowchart LR
  DATA["Q on data actions"] --> FIT["Fit Bellman"]
  OOD["Q on π actions"] --> PEN["Penalty ↑"]
  FIT --> SAFE["Conservative Q"]
  PEN --> SAFE
```

---

## Other practical patterns

| Approach | Intuition |
|----------|-----------|
| BC / KL to \(\mu\) | Don’t leave behavior support |
| Advantage-weighted regression | Upsample good in-support actions |
| Policy constraints | Optimize \(\pi\) inside trust region of \(\mu\) |
| Only evaluate known actions | Restrict \(\arg\max\) to dataset support (discrete) |

---

## Where this shows up in code

Conceptual penalty term:

```python
# Not a full CQL impl — intuition only
cql_penalty = (q_pi_actions - q_data_actions).mean()
loss = bellman_mse + alpha * cql_penalty
```

Production offline RL needs careful tuning; this module’s homework only demonstrates the **failure** without conservatism.

---

## Check yourself

1. What does a conservative method try to prevent?
2. In one sentence, what does a CQL-style term do to OOD actions?
3. Name one simpler alternative to full CQL.

<details>
<summary>Answers</summary>

1. Overestimation of unsupported / OOD actions that derails the policy.  
2. Penalizes large Q-values on actions drawn from \(\pi\) relative to data actions.  
3. BC regularization, KL-to-behavior constraints, AWR-style weighted regression.

</details>

---

## What’s next

Run the lab and homework, then Capstone Module 12.

**Next module hub:** [12 — Capstone](../../12-capstone/theory.md)

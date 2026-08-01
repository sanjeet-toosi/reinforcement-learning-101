# Lesson 3 — Off-Policy Recap

← [Optimism & uncertainty](./02_optimism_and_uncertainty.md) · [Hub](../theory.md) · Next → [Offline RL & shift](./04_offline_rl_and_shift.md)

---

## Learning objectives

- Distinguish behavior policy \(\mu\) from target policy \(\pi\)
- Recall importance sampling and Q-learning’s off-policy backup
- Place replay buffers on the off-policy spectrum

---

## Definitions

| Policy | Role |
|--------|------|
| Behavior \(\mu\) | Generates data (acts in env) |
| Target \(\pi\) | Policy we evaluate or improve |

**On-policy:** \(\mu=\pi\) (SARSA, REINFORCE, PPO).  
**Off-policy:** \(\mu\neq\pi\) allowed (Q-learning, DQN with replay, IS-MC).

---

## Mechanisms

**Importance sampling** (returns):

\[
G^{\mathrm{IS}} \propto G\prod_t\frac{\pi(a_t|s_t)}{\mu(a_t|s_t)}
\]

High variance when \(\pi\) and \(\mu\) diverge.

**Q-learning backup** uses \(\max_{a'}Q(s',a')\) — target greedy — while behavior may be ε-greedy. No explicit IS; bootstrap + max.

**Replay:** store \((s,a,r,s')\) from past \(\mu_i\); train as if off-policy. Stabilizes DQN; dangerous if misused for pure on-policy PG without ratios.

```mermaid
flowchart LR
  MU["Behavior μ"] --> D["Data"]
  D --> LEARN["Learn about π"]
  PI["Target π"] --> LEARN
```

---

## Where this shows up in code

```python
# DQN: act with ε-greedy μ, train toward greedy target
a = epsilon_greedy(Q, s, eps)
buffer.add(s, a, r, s2, done)
# sample batch; target = r + γ max_a' Q_target(s', a')
```

PPO is on-policy but uses IS ratios **within** a short trust region of \(\mu=\pi_{\mathrm{old}}\).

---

## Check yourself

1. Define behavior vs target policy.
2. Why is Q-learning off-policy?
3. Why can’t you naively drop replay into REINFORCE?

<details>
<summary>Answers</summary>

1. \(\mu\) collects data; \(\pi\) is what we evaluate/improve.  
2. Behavior can be ε-greedy while the backup targets the greedy policy.  
3. REINFORCE’s score-function estimator assumes actions from current \(\pi\); old data needs IS / corrections and still hurts.

</details>

---

## What’s next

Lesson 4 — offline RL: when you **cannot** collect more data.

Next → [Offline RL & shift](./04_offline_rl_and_shift.md)

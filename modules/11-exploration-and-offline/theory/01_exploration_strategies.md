# Lesson 1 — Exploration Strategies

← [Theory hub](../theory.md) · Next → [Optimism & uncertainty](./02_optimism_and_uncertainty.md)

---

## Learning objectives

- Compare ε-greedy, Boltzmann / softmax, entropy regularization, and action noise
- Match strategies to discrete vs continuous action spaces
- Know that exploration is not free — it costs return short-term

---

## Real-world analogy

Tourists: always return to the same café (exploit), randomly try a new street each night (ε-greedy), prefer lively neighborhoods but still wander (soft max / entropy), or jitter their GPS path (action noise). Same goal — information — different mechanisms.

---

## Menu of strategies

| Strategy | Mechanism | Typical home |
|----------|-----------|--------------|
| ε-greedy | With prob \(\varepsilon\), uniform random action | Tabular / DQN |
| Boltzmann | \(\pi(a)\propto e^{Q(a)/\tau}\) | Discrete Q |
| Entropy bonus | Maximize \(\mathcal{H}(\pi)\) in PG/AC/PPO | Soft actor–critic vibes / PPO |
| Gaussian noise | \(a=\mu_\theta(s)+\sigma\epsilon\) | Continuous PG |
| OU / correlated noise | Temporally correlated jitter | Classic DDPG |
| Intrinsic reward | Bonus for novelty / prediction error | Research / hard explore |

```mermaid
flowchart LR
  D[Discrete] --> EG[ε-greedy]
  D --> B[Boltzmann]
  D --> ENT[Entropy on softmax π]
  C[Continuous] --> N[Gaussian / OU noise]
  C --> ENT2[Entropy on σ]
```

---

## Scheduling

- **ε decay:** start high, anneal to small floor (e.g. 0.01)
- **σ anneal:** shrink exploration noise as policy improves
- **Temperature \(\tau\):** high → uniform; low → greedy

Never anneal to *literal* zero exploration in non-stationary or deceptive envs without thinking.

---

## Where this shows up in code

Lab: [`../labs/lab_01_exploration.py`](../labs/lab_01_exploration.py)

```python
if rng.random() < epsilon:
    a = env.action_space.sample()
else:
    a = int(Q[s].argmax())
```

Policy-gradient style: exploration is *inside* \(\pi_\theta\) (stochastic policy), not a separate ε wrapper.

---

## Pseudocode — ε-greedy vs entropy PG

```text
ε-greedy: a ← U(A) w.p. ε else argmax Q
PG:       a ~ π_θ; loss includes −β H(π_θ)
```

---

## Check yourself

1. What does \(\varepsilon=0\) mean for ε-greedy?
2. How does a Gaussian policy explore without ε-greedy?
3. Name one risk of annealing exploration too fast.

<details>
<summary>Answers</summary>

1. Pure greedy w.r.t. current \(Q\) — no directed random explores.  
2. Samples \(a\sim\mathcal{N}(\mu_\theta(s),\sigma)\); \(\sigma\) or learned std provides noise.  
3. Premature commitment to a suboptimal policy; hard to rediscover better modes.

</details>

---

## What’s next

Lesson 2 — optimism in the face of uncertainty (UCB-style thinking).

Next → [Optimism & uncertainty](./02_optimism_and_uncertainty.md)

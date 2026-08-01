# Lesson 3 — A2C-Style Training

← [Advantage functions](./02_advantage_functions.md) · [Hub](../theory.md) · Next → [Joint learning pitfalls](./04_joint_learning_pitfalls.md)

---

## Learning objectives

- Assemble policy, value, and entropy losses into one step
- Contrast A2C (synchronous) with the historical A3C story at a high level
- Implement a CartPole actor–critic loop

---

## Real-world analogy

A sports team practices: players adjust tactics (actor) while the analyst updates expected point totals (critic) from the *same* scrimmage footage. Synchronous A2C = one coaching staff reviewing shared film; A3C = many teams practicing in parallel and shipping gradients home.

---

## Losses (minimize)

\[
\mathcal{L}
= \underbrace{-\mathbb{E}[\log\pi_\theta(A|S)\,\hat{A}]}_{\mathcal{L}_\pi}
+ c_v\underbrace{\mathbb{E}[(\hat{R}-V_w(S))^2]}_{\mathcal{L}_V}
- c_e\underbrace{\mathbb{E}[\mathcal{H}(\pi_\theta(\cdot|S))]}_{\text{entropy bonus}}
\]

\(\hat{R}\) = return or bootstrap target used for the critic; \(\hat{A}\) = advantage for the actor (often \(\hat{R}-V\)).

---

## Training loop (single-env A2C-style)

```text
for iteration:
  collect T steps (or 1 episode) with π_θ
  compute Â_t and targets with V_w
  L ← policy + c_v * value - c_e * entropy
  zero_grad; L.backward(); step
```

Classic A2C used multiple parallel envs for fresher, more diverse batches; for this course, one CartPole env is enough if you batch over steps/episodes.

```mermaid
flowchart TB
  COL["Collect rollout"] --> ADV["Compute Â, targets"]
  ADV --> LOSS["L_π + c_v L_V − c_e H"]
  LOSS --> OPT["Optimizer step"]
  OPT --> COL
```

---

## Where this shows up in code

[`../labs/lab_01_a2c.py`](../labs/lab_01_a2c.py) — stub pieces  
[`../homework/actor_critic_cartpole.py`](../homework/actor_critic_cartpole.py) — full train

```python
dist = Categorical(logits=actor(obs))
entropy = dist.entropy().mean()
logp = dist.log_prob(actions)
policy_loss = -(logp * advantages.detach()).mean()
value_loss = F.mse_loss(values, returns)
loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
```

---

## Hyperparameter starting points (CartPole)

| Knob | Try |
|------|-----|
| \(\gamma\) | 0.99 |
| LR | \(1\mathrm{e}{-3}\) to \(3\mathrm{e}{-3}\) (Adam) |
| \(c_v\) | 0.5 |
| \(c_e\) | 0.01 |
| rollout length | episode or 5–20 steps |

---

## Check yourself

1. Write the three terms in a typical A2C loss.
2. Why detach advantages in the policy loss?
3. What does “synchronous” refer to in A2C vs A3C?

<details>
<summary>Answers</summary>

1. Policy (advantage-weighted), value MSE, entropy bonus.  
2. Advantages are treated as constants for the score-function estimator; critic trained separately.  
3. A2C waits / aggregates parallel env workers in lockstep; A3C had asynchronous Hogwild-style updates.

</details>

---

## What’s next

Lesson 4 catalogs joint-learning failure modes you will hit.

Next → [Joint learning pitfalls](./04_joint_learning_pitfalls.md)

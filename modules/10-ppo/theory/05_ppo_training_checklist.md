# Lesson 5 — PPO Training Checklist

← [GAE](./04_gae.md) · [Hub](../theory.md) · Next → [Common PPO bugs](./06_common_ppo_bugs.md)

---

## Learning objectives

- Order the PPO loop: rollout → GAE → epochs/minibatches → optimize
- Pick sane default hyperparameters for Pendulum-scale tasks
- Know what to log every iteration

---

## Loop structure

```text
for iter = 1…N:
  # 1) Rollout
  collect T steps with π_θ; store obs, act, logp, rew, done, vals
  # 2) Advantages
  compute GAE + returns; optionally normalize advantages
  # 3) Optimize
  for epoch = 1…K:
    for minibatch in shuffle(data):
      evaluate new logp, values, entropy
      L ← -L_clip + c_v L_v - c_e H
      Adam step (grad clip)
  # 4) Log
  record mean return, KL, clip frac, losses
```

```mermaid
flowchart TB
  RO[Rollout T steps] --> GAE[GAE + returns]
  GAE --> EP[K epochs]
  EP --> MB[Minibatches]
  MB --> OPT[Clip loss + value + entropy]
  OPT --> LOG[Logs / eval]
  LOG --> RO
```

---

## Default hyperparams (starting point)

| Hyperparameter | Typical |
|----------------|---------|
| \(\gamma\) | 0.99 |
| \(\lambda\) (GAE) | 0.95 |
| \(\varepsilon\) clip | 0.2 |
| Epochs \(K\) | 5–15 |
| Minibatch size | 64–256 |
| Rollout \(T\) | 2048 (or smaller for CartPole) |
| Adam LR | \(3\mathrm{e}{-4}\) |
| Grad clip | 0.5 |
| \(c_v\) | 0.5 |
| \(c_e\) | 0.0–0.01 |

Pendulum: continuous Gaussian actor (mean + log_std); critic scalar \(V(s)\).

---

## Where this shows up in code

Homework: [`../homework/ppo_pendulum.py`](../homework/ppo_pendulum.py)  
Mini-project: ablate \(\varepsilon\) and \(K\).

---

## Logging checklist

- [ ] Episode return (mean / std across recent episodes)
- [ ] `policy_loss`, `value_loss`, `entropy`
- [ ] Approx KL: \(\mathrm{mean}(old\_logp - new\_logp)\)
- [ ] Clip fraction
- [ ] Explained variance of \(V\) vs returns

---

## Check yourself

1. Order the four phases of one PPO iteration.
2. Why shuffle minibatches each epoch?
3. Name one metric that indicates updates are too large.

<details>
<summary>Answers</summary>

1. Rollout → GAE → multi-epoch optimize → log/eval.  
2. Reduce gradient correlation; standard SGD practice on the buffer.  
3. High KL or clip fraction ≈ 1, or ratio mean far from 1.

</details>

---

## What’s next

Lesson 6 — the bugs that waste weekends.

Next → [Common PPO bugs](./06_common_ppo_bugs.md)

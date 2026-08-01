# Exam 03 — PPO Practical (Math + Bugs)

**Time:** 75 minutes · **Pass:** ≥ 80% · **Total:** 50 points  
**Closed book.** Related: [Module 10](../modules/10-ppo/), [Project 03](../projects/03-continuous-control-ppo/).  
Default continuous env in this course: **Pendulum-v1** (MuJoCo not required).

---

## Part A — Math (20 points)

### A1. Probability ratio (5 pts)

Define \(r_t(\theta)\) used in PPO in terms of \(\pi_\theta\) and \(\pi_{\theta_{\text{old}}}\).

### A2. Clipped objective (8 pts)

Write \(L^{CLIP}(\theta)\) (expectation form) with clip range \(\epsilon\). In one sentence: what behavior does clipping enforce when \(r_t\) tries to move far from 1?

### A3. GAE (7 pts)

Write the TD residual \(\delta_t\) and the GAE advantage \(A_t\) as the discounted sum of \(\delta\) with parameter \(\lambda\). What do \(\lambda=0\) and \(\lambda=1\) resemble?

---

## Part B — Conceptual (14 points)

### B1. Why not huge step sizes? (5 pts)

TRPO/PPO motivate limiting policy change each update. Give the intuition (KL / performance collapse), not a full proof.

### B2. Value loss & entropy (5 pts)

PPO typically optimizes policy surrogate + value loss − entropy bonus. What does the entropy term encourage? Name one risk if `ent_coef` is too large.

### B3. Pendulum actions (4 pts)

For a Gaussian policy on Pendulum, why do you often squash or bound actions / tune `log_std`? What goes wrong if actions are consistently saturated at the env limits?

---

## Part C — What’s wrong with this code? (16 points)

### C1. Ratio without old log-prob (8 pts)

```python
log_prob = dist.log_prob(actions)           # current θ only
ratio = torch.exp(log_prob - log_prob.detach())
loss = -(torch.min(ratio * adv, torch.clamp(ratio, 1-eps, 1+eps) * adv)).mean()
```

What is wrong with `ratio`? What must be stored from rollout collection?

### C2. GAE bootstrap (8 pts)

```python
# episode truncated at horizon T but not terminal
advantages = np.zeros(T)
gae = 0.0
for t in reversed(range(T)):
    delta = rewards[t] + gamma * values[t+1] - values[t]  # values[T] = 0 always
    gae = delta + gamma * lam * gae
    advantages[t] = gae
```

In Gymnasium, truncation ≠ termination. What is wrong with always setting the bootstrap value at the end to 0? How should the end of a truncated rollout be handled?

---

## Answer key

<details>
<summary>Click to reveal answers (after you finish)</summary>

### A1 (5)
\(r_t(\theta) = \dfrac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}\).

### A2 (8)
\[
L^{CLIP}(\theta)=\mathbb{E}_t\Big[\min\big(r_t(\theta)A_t,\ \mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t\big)\Big].
\]
Clipping removes incentive for large policy ratio updates that would over-optimize on the current batch (conservative trust-region-like behavior).

### A3 (7)
\(\delta_t = R_{t+1} + \gamma V(s_{t+1}) - V(s_t)\) (mask terminals).  
\(A_t = \sum_{l=0}^{\infty}(\gamma\lambda)^l \delta_{t+l}\).  
\(\lambda=0\): one-step advantage; \(\lambda=1\): Monte Carlo-like (high variance) advantage / λ-return style.

### B1 (5)
Large unconstrained updates can destroy a good policy (high KL); optimizing the surrogate too far from \(\theta_{\text{old}}\) yields poor true performance.

### B2 (5)
Entropy encourages exploration / prevents premature collapse to a delta policy. Too large → overly random actions, slow or no learning.

### B3 (4)
Env torque is bounded; unbounded Gaussian samples waste probability mass outside limits or require clipping that biases log-probs if ignored. Persistent saturation → poor gradient signal / wrong log_prob if you clip actions without accounting for it.

### C1 (8)
`log_prob.detach()` is still from **current** \(\theta\), so ratio ≈ 1 always. Must store `old_log_prob` from the behavior policy at collection time and use `ratio = exp(new_log_prob - old_log_prob)`.

### C2 (8)
On **truncation**, the true state continues; bootstrap with \(V(s_T)\) (via `last_value`) instead of 0. Use 0 only when `terminated` is True. Mixing them up biases advantages on time-limit envs like Pendulum.

**Scoring:** A20 + B14 + C16 = 50. Pass if \(\ge 40\) points (80%).

</details>

# Lesson 4 — DQN Loss Math

← [Target network](./03_target_network.md) · [Hub](../theory.md) · Next → [Training loop](./05_training_loop_cartpole.md)

---

## Learning objectives

- Write \(y\) with terminal masking
- Form the MSE / Huber loss on \(Q_\theta(s,a)\)
- Use `gather` for chosen actions; `max` on next state
- Keep targets constant w.r.t. \(\theta\) (`detach` / `no_grad`)

---

## Target definition

For a transition \((s,a,r,s',d)\) with \(d\in\{0,1\}\):

\[
y = r + \gamma\, (1-d)\, \max_{a'} Q_{\theta^-}(s', a')
\]

Vectorized over a batch of size \(B\):

\[
\mathbf{y} = \mathbf{r} + \gamma\, (1-\mathbf{d}) \odot \max_{a'} Q_{\theta^-}(s', a')
\]

---

## Loss

\[
L(\theta) = \frac{1}{B}\sum_{i=1}^{B} \ell\big( Q_\theta(s_i,a_i) - y_i \big)
\]

| \(\ell\) | Use |
|----------|-----|
| Square \(\tfrac12 u^2\) | Classic / fine for CartPole |
| Huber (smooth L1) | More robust to outliers (Atari default often) |

Semi-gradient: **stop gradient into \(y\)**.

---

## Indexing cheat sheet (PyTorch)

```python
# q_online: (B, n_actions)
q_sa = q_online.gather(1, actions)  # actions (B,1) → (B,1)

with torch.no_grad():
    q_next = q_target(next_obs).max(dim=1, keepdim=True).values  # (B,1)
    y = rewards + gamma * (1.0 - dones) * q_next

loss = F.mse_loss(q_sa, y)
# or F.smooth_l1_loss(q_sa, y)
```

ASCII shapes:

```text
obs:        (B, obs_dim)
q_online:   (B, n_actions)
actions:    (B, 1) long
q_sa:       (B, 1)
q_next_max: (B, 1)
y:          (B, 1)
```

```mermaid
flowchart TB
  obs --> Qonline["Q_θ(obs)"]
  Qonline --> gather["gather action a"]
  next --> Qtarg["Q_{θ⁻}(next)  no_grad"]
  Qtarg --> maxa["max over actions"]
  maxa --> y["y = r + γ(1-d) max"]
  r --> y
  d --> y
  gather --> loss["ℓ(Q_θ(s,a), y)"]
  y --> loss
```

---

## Double DQN (optional awareness)

Maximization bias: classic DQN max uses \(\theta^-\) for both **choice** and **evaluation**. Double DQN:

\[
y = r + \gamma Q_{\theta^-}\big(s',\, \arg\max_{a'} Q_\theta(s',a')\big)
\]

Not required for CartPole homework; know it exists for interviews.

---

## Reward & γ scaling

Loss lives in **reward units**. If rewards are huge, \(y\) huge → large gradients. Atari often clips rewards to \(\{-1,0,+1\}\). CartPole rewards are \(+1\) per step — usually fine with small lr.

Wrong \(\gamma\) (e.g. \(0\)) → myopic; \(\gamma\ge 1\) on long episodes → unstable magnitudes.

---

## Where this shows up in code

[`homework/dqn_cartpole.py`](../homework/dqn_cartpole.py) — `compute_td_loss(...)`.

---

## Failure modes

| Bug | Symptom |
|-----|---------|
| No `detach`/`no_grad` on \(y\) | Unstable; target gets gradients |
| `max` on wrong dim | Shape / silent wrong target |
| `gather` with wrong action dtype/shape | Runtime error or wrong Q |
| `dones` float not broadcast | Shape bugs |
| Train on truncated as terminal | Short-sighted Q |

---

## Check yourself

1. Write \(y\) with done mask \((1-d)\).
2. Why `gather` on the online net?
3. Why `torch.no_grad()` around the target net?
4. What changes in Double DQN’s target?

<details>
<summary>Answers</summary>

1. \(y=r+\gamma(1-d)\max_{a'}Q_{\theta^-}(s',a')\).  
2. Select \(Q_\theta(s,a)\) for the action actually taken.  
3. Targets must be constants — no grad into \(\theta^-\).  
4. Action chosen by online net; value evaluated by target net.

</details>

---

## What’s next

Wire env loop + buffer + loss into a CartPole trainer.

Next → [Training loop](./05_training_loop_cartpole.md)

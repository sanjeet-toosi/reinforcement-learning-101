# Lesson 1 — Critic as Baseline

← [Theory hub](../theory.md) · Next → [Advantage functions](./02_advantage_functions.md)

---

## Learning objectives

- Connect Module 08’s baseline \(b(s)\) to a learned critic \(V_w(s)\)
- Separate actor parameters \(\theta\) from critic parameters \(w\)
- See why a good critic lowers variance of the policy gradient

---

## Real-world analogy

A coach (critic) estimates “how good is this game state?” so players (actor) get credit for moves that beat the *expected* outcome, not raw final score alone. The coach can be wrong — but a calibrated coach makes feedback less noisy.

---

## From baseline to critic

REINFORCE+baseline:

\[
\nabla_\theta J \approx \sum_t \nabla_\theta\log\pi_\theta(A_t|S_t)\,(G_t - b(S_t))
\]

Set \(b(s)=V_w(s)\) and fit \(w\) by regression to returns (or TD targets):

\[
\mathcal{L}(w)=\mathbb{E}\big[(G_t - V_w(S_t))^2\big]
\]

**Actor–critic** means: update \(\pi_\theta\) with a critic-derived signal; update the critic toward better value estimates — typically every step or every short rollout, not only with pure MC at episode end.

```mermaid
flowchart LR
  S --> V["Critic V_w(s)"]
  S --> PI["Actor π_θ"]
  PI --> A
  G["Return / target"] --> Err["G − V"]
  V --> Err
  Err --> PG["Actor update"]
  Err --> Fit["Critic update"]
```

---

## Two timescales (intuition)

- **Critic** should track \(v_\pi\) for the *current* actor — a moving target as \(\pi\) changes.
- **Actor** should not outrun the critic forever (garbage advantages).

In practice: same optimizer with different loss weights, or separate LRs. Module 10’s PPO reuses data carefully; classic A2C updates more aggressively online.

---

## Where this shows up in code

```python
logits = actor(s)
v = critic(s).squeeze(-1)
dist = Categorical(logits=logits)
a = dist.sample()
# ... step env, compute target or G ...
adv = target - v.detach()
actor_loss = -(dist.log_prob(a) * adv)
critic_loss = F.mse_loss(v, target)
```

Shared trunk: `features = trunk(s)` then `actor_head(features)`, `critic_head(features)`.

---

## Pseudocode

```text
sample a ~ π_θ(·|s)
observe r, s'
target ← G or r + γ V_w(s')   # next lessons
δ ← target − V_w(s)
θ ← θ + α_θ ∇logπ_θ(a|s) δ
w ← w − α_w ∇_w (δ)^2         # or MSE(target, V)
```

---

## Check yourself

1. What function does the critic approximate in the baseline view?
2. Why detach \(V\) when forming the advantage for the actor loss?
3. Name one cost of a bad critic.

<details>
<summary>Answers</summary>

1. \(v_\pi(s)\) (state value under the current policy).  
2. So the policy gradient does not flow into the critic path through \(\hat A\); critic has its own loss.  
3. Biased / noisy advantages → unstable or wrong actor updates.

</details>

---

## What’s next

Lesson 2 formalizes advantages \(A^\pi=Q^\pi-V^\pi\) and estimators (MC, TD, n-step).

Next → [Advantage functions](./02_advantage_functions.md)

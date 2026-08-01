# Lesson 4 — Joint Learning Pitfalls

← [A2C-style training](./03_a2c_style_training.md) · [Hub](../theory.md)

---

## Learning objectives

- Diagnose unstable actor–critic training with a short checklist
- Recognize value scale mismatch, moving-target critic, and entropy collapse
- Know when to simplify (freeze critic, shorten rollout, switch to PPO)

---

## Real-world analogy

Teaching a student while rewriting the answer key every minute: both can be “learning,” yet grades become meaningless. Actor–critic fails the same way when \(\pi\) and \(V\) chase each other without a stable target.

---

## Pitfall catalog

| Symptom | Likely cause | Try |
|---------|--------------|-----|
| Returns noisy / no learning | Bad \(\hat A\) scale; LR too high | Normalize adv; lower LR |
| Value loss ↓ but policy dies | Critic OK, actor overstepping | Lower actor LR; raise entropy |
| Entropy → 0 in few updates | Overconfident logits | Entropy coef ↑; logit clip |
| Exploding gradients | Huge returns on long episodes | \(\gamma\); reward scale; grad clip |
| Works MC, fails TD | Bootstrap with bad \(V\) | Warm up \(V\); use n-step |
| Shared trunk interference | Conflicting grads | Separate nets or grad balance |

```mermaid
flowchart TB
  P[Problem] --> E{Entropy collapsed?}
  E -->|yes| FIX1[↑ entropy / ↓ LR]
  E -->|no| V{Value loss sane?}
  V -->|no| FIX2[Fix targets / masks]
  V -->|yes| A{Adv magnitude OK?}
  A -->|no| FIX3[Normalize / re-scale]
  A -->|yes| D[Data / env bug]
```

---

## Moving targets

Every actor update changes \(v_\pi\). The critic’s labels shift. Mitigations:

- Shorter steps / target networks (more DQN-like; less common in vanilla A2C)
- PPO’s multi-epoch but *clipped* updates (Module 10)
- Larger batch of parallel envs for stabler \(\hat A\)

---

## Where this shows up in code

Log these every N updates:

```python
logs = {
    "return": episode_return,
    "value_loss": value_loss.item(),
    "policy_loss": policy_loss.item(),
    "entropy": entropy.item(),
    "adv_mean": advantages.mean().item(),
    "adv_std": advantages.std().item(),
    "grad_norm": total_grad_norm(params),
}
```

If `adv_std` is \(10^6\) or \(10^{-6}\), fix scaling before tuning anything fancy.

---

## Pseudocode — triage

```text
if entropy < ε: increase c_e or reset policy head
if |adv| absurd: normalize or check reward scale
if value_loss NaN: check bootstrap mask / LR
if no improvement 50 episodes: overfit one batch of fixed rollouts (sanity)
```

---

## Check yourself

1. Name two logs you should plot besides episode return.
2. Why can a decreasing value loss coexist with a failing policy?
3. Give one reason Capstone/PPO often replaces raw A2C for continuous control.

<details>
<summary>Answers</summary>

1. Entropy, value loss, advantage mean/std, grad norm.  
2. Critic may fit whatever the actor currently does while the actor’s updates are harmful/noisy.  
3. Trust-region / clipping + GAE stabilize multi-epoch reuse of rollouts.

</details>

---

## What’s next

Implement the lab and homework, then enter Module 10 for PPO.

**Next module hub:** [10 — PPO](../../10-ppo/theory.md)

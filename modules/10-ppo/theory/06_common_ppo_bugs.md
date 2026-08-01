# Lesson 6 — Common PPO Bugs

← [PPO training checklist](./05_ppo_training_checklist.md) · [Hub](../theory.md)

---

## Learning objectives

- Diagnose **ratio explosion**, **wrong `old_logprob`**, **advantage normalization mistakes**, and **value clipping confusion**
- Apply a fix checklist before retuning hyperparameters
- Know what “healthy” ratios / KL look like early in training

---

## Bug 1 — Ratio explosion

**Symptom:** `ratio` has values like \(10^6\), NaN losses, policy collapses.

**Causes:**
- Too many epochs / too high LR without clip working (clip helps but `exp(new-old)` can still overflow before clamp in related metrics)
- `old_logprob` not matching the action / distribution family
- Updating policy *during* rollout collection mid-trajectory inconsistently

**Fixes:**
- `ratio = exp(clamp(new_logp - old_logp, -20, 20))` for numerics (clip objective still uses \(\varepsilon\))
- Reduce LR or epochs; verify Gaussian `log_std` not exploding
- Log `ratio.max()` every iteration

---

## Bug 2 — Wrong `old_logprob`

**Symptom:** Learning unstable even with “correct” clip code; KL nonsense; ratio ≠ 1 at epoch start.

**Causes:**
- Recomputing “old” logprob with **current** weights
- Storing logprob of a **different** action than taken
- Discrete vs continuous mismatch (`log_prob` sum over action dims forgotten)
- Not using `detach()` / storing numpy then corrupting dtype

**Fixes:**
- At epoch 0, minibatch 0: `assert torch.allclose(ratio.mean(), ones, atol=1e-3)` (approx)
- Store logprob at sample time: `old_logp = dist.log_prob(a).detach()`
- For multivariate Gaussian: sum over action dimension explicitly

```python
# WRONG: old_logp recomputed after optimizer steps without buffer
# RIGHT:
buffer.add(logp=dist.log_prob(action).detach())
```

---

## Bug 3 — Advantage normalization mistakes

**Symptom:** Dead learning or huge policy steps after “harmless” normalization.

**Causes:**
- Normalizing with std **including** padding / invalid steps
- Normalizing per minibatch inconsistently across epochs (usually OK) vs forgetting to use the **same** advantages as stored
- Dividing by std ≈ 0 when batch advantages constant
- Normalizing **returns** the same way you normalize advantages (value targets ruined)

**Fixes:**
- Normalize advantages once over the rollout (valid steps only):  
  `adv = (adv - adv.mean()) / (adv.std() + 1e-8)`
- Do **not** normalize returns unless you know why
- Mask dones / paddings before mean/std

---

## Bug 4 — Value clipping confusion

**Symptom:** Value loss “implemented like the paper” but training worse; confusion with policy clip.

**Facts:**
- **Policy clip** applies to probability ratio \(r_t(\theta)\).
- **Value clip** (optional, used in some codebases): clip \(V_\theta(s)\) to stay near \(V_{\mathrm{old}}(s)\) when forming the value objective:

\[
L^{V}=\mathbb{E}\Big[\max\big((V_\theta-R)^2,(V_{\mathrm{clip}}-R)^2\big)\Big]
\]

with \(V_{\mathrm{clip}}=V_{\mathrm{old}}+\mathrm{clip}(V_\theta-V_{\mathrm{old}},-\varepsilon_v,\varepsilon_v)\).

**Confusion:** applying `clamp` to returns, or reusing policy \(\varepsilon\) blindly, or thinking value clip is required for PPO — it is **optional**. Many successful PPO impls use plain MSE on returns.

**Fixes:**
- Get unclipped value MSE working first
- Only then add value clipping; keep \(\varepsilon_v\) separate in code comments

```mermaid
flowchart TB
  B[Unstable PPO] --> Q1{ratio≈1 at start of opt?}
  Q1 -->|no| F1[Fix old_logprob]
  Q1 -->|yes| Q2{ratio.max huge later?}
  Q2 -->|yes| F2[LR / epochs / log_std]
  Q2 -->|no| Q3{returns normalized by mistake?}
  Q3 -->|yes| F3[Only normalize adv]
  Q3 -->|no| Q4{value clip cargo-culted?}
  Q4 -->|yes| F4[Plain MSE first]
```

---

## Where this shows up in code

Homework [`../homework/ppo_pendulum.py`](../homework/ppo_pendulum.py) — implement carefully; add asserts in `__main__` smoke tests.

Mini-project: intentionally break `old_logprob` once and watch ratio diagnostics — then fix.

---

## Quick assert pack

```python
with torch.no_grad():
    r0 = torch.exp(new_logp - old_logp)
    assert r0.mean().item() < 1.5  # at first minibatch of first epoch, should be ~1
assert torch.isfinite(policy_loss)
assert advantages.shape == returns.shape
```

---

## Check yourself

1. At the first optimization step after rollout, what should \(r_t\) be?
2. Why is normalizing returns usually wrong when you meant advantages?
3. Is value clipping required for “real PPO”?
4. Name one cause of ratio explosion besides high LR.

<details>
<summary>Answers</summary>

1. Approximately \(1\).  
2. Returns are value regression targets; rescaling them changes what \(V\) fits unless you also rescale \(V\).  
3. No — optional; policy ratio clipping is the defining piece.  
4. Wrong old logprobs, exploding `log_std`, too many epochs, missing action-dim sum on `log_prob`.

</details>

---

## What’s next

Implement [`../labs/lab_01_gae.py`](../labs/lab_01_gae.py) and [`../homework/ppo_pendulum.py`](../homework/ppo_pendulum.py). Then Module 11 for exploration/offline.

**Next module hub:** [11 — Exploration & Offline](../../11-exploration-and-offline/theory.md)

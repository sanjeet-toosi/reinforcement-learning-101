# Theory Hub — Module 10: PPO

This hub is your **table of contents**. PPO is the default on-policy deep RL algorithm in industry for a reason — but only if you implement the bookkeeping correctly.

**Self-teach rule:** After each lesson, answer “Check yourself” closed-book. You should be able to explain why we *reuse* trajectories for several epochs and why clipping exists.

**Prerequisites:** Modules 08–09. Comfort with \(\log\pi\), advantages, and Gaussian policies for continuous actions.

---

## Mental model for the whole module

```text
Collect rollout with π_θ_old
  → Estimate advantages (GAE) and returns
  → For K epochs / minibatches:
       r(θ) = π_θ(a|s) / π_θ_old(a|s)
       L_clip = min( rÂ , clip(r)Â )
       Also: value loss (+ optional value clip), entropy bonus
  → Do NOT take huge policy steps that invalidate the samples
```

PPO ≈ “reuse on-policy data carefully, refuse updates that are too large.”

---

## Architecture overview

```mermaid
flowchart TB
  ROLL["Rollout buffer\n(s,a,r,done,logπ_old,v)"] --> GAE["GAE + returns"]
  GAE --> MB["Minibatches × K epochs"]
  MB --> RATIO["r = exp(logπ − logπ_old)"]
  RATIO --> CLIP["L_clip"]
  MB --> VLOSS["Value loss"]
  MB --> ENT["Entropy bonus"]
  CLIP --> STEP["Adam step"]
  VLOSS --> STEP
  ENT --> STEP
```

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [From TRPO to PPO](./theory/01_from_trpo_to_ppo.md) | Trust region intuition | 35–45 min |
| 2 | [Surrogate objective](./theory/02_surrogate_objective.md) | Ratio \(r_t(\theta)\); IS view | 45–60 min |
| 3 | [Clipping math](./theory/03_clipping_math.md) | When clip binds; pessimistic bound | 45–60 min |
| 4 | [GAE](./theory/04_gae.md) | \(\delta_t\), \(\hat{A}_t^{\mathrm{GAE}}\) | 50–70 min |
| 5 | [PPO training checklist](./theory/05_ppo_training_checklist.md) | Loop, hypers, logging | 40–50 min |
| 6 | [Common PPO bugs](./theory/06_common_ppo_bugs.md) | Ratio, old_logprob, adv norm, value clip | 45–60 min |

---

## Master equations

**Clipped surrogate (maximize):**

\[
L^{\mathrm{CLIP}}(\theta)=\mathbb{E}_t\Big[\min\big(r_t(\theta)\hat{A}_t,\;\mathrm{clip}(r_t(\theta),1-\varepsilon,1+\varepsilon)\hat{A}_t\big)\Big]
\]

**GAE:**

\[
\delta_t = r_t + \gamma V(s_{t+1})(1-d_t) - V(s_t),\qquad
\hat{A}_t = \sum_{l=0}^{T-t-1}(\gamma\lambda)^l \delta_{t+l}
\]

---

## Done when

- [`labs/lab_01_gae.py`](./labs/lab_01_gae.py) and [`homework/ppo_pendulum.py`](./homework/ppo_pendulum.py) pass your checks
- You can debug ratio explosion and wrong `old_logprob` without a tutorial open
- Mini-project ablations match intuition (too-large \(\varepsilon\) or too many epochs → instability)
- [Quiz](./quizzes/quiz.md) feels like review

**Next module:** [11 — Exploration & Offline](../11-exploration-and-offline/theory.md)

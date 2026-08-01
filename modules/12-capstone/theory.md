# Theory Hub — Module 12: Capstone

This hub is your **table of contents**. The science is done in Modules 01–11; this module is **engineering judgment** — what to build, how to prove it works, and how to ship it.

**Self-teach rule:** Treat each lesson as a checklist for your write-up. If you cannot answer a “Check yourself” for *your* project, your design is incomplete.

**Prerequisites:** At least one of DQN (07), Actor–Critic (09), or PPO (10) completed end-to-end.

---

## Mental model for the whole module

```text
Choose env + success metric
  → Pick algorithm family that fits action space & horizon
  → Freeze a baseline config
  → Ablate ONE change at a time (seeds ≥ 3 when possible)
  → Evaluate with a protocol you wrote BEFORE peeking at test seeds
  → Export policy for inference / demo
  → Defend: why this algo, what failed, what’s next
```

---

## Capstone flow

```mermaid
flowchart LR
  ENV["Env choice"] --> DES["Experiment design"]
  DES --> TRAIN["Train + ablate"]
  TRAIN --> EVAL["Eval protocol"]
  EVAL --> SHIP["Inference artifact"]
  SHIP --> DEF["Defense / write-up"]
```

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [Choosing an env](./theory/01_choosing_an_env.md) | Scope that fits your stack | 30–40 min |
| 2 | [Experiment design & ablations](./theory/02_experiment_design_and_ablations.md) | One-factor changes | 40–50 min |
| 3 | [Evaluation protocols](./theory/03_evaluation_protocols.md) | Seeds, metrics, honesty | 40–50 min |
| 4 | [Shipping inference](./theory/04_shipping_inference.md) | Checkpoint → rollout script | 35–45 min |

---

## Done when

- [`deliverables/DELIVERABLES.md`](./deliverables/DELIVERABLES.md) is complete
- [Quiz](./quizzes/quiz.md) defense questions answered for *your* project
- You could present a 10-minute walkthrough without slides of code you did not write

**Curriculum complete.** Return to [exams](../../exams/) and [interviews](../../interviews/) for closed-book checks.

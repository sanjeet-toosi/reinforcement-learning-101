# Module 12 — Capstone

**Goal:** Ship a complete RL project: choose an environment, design experiments and ablations, evaluate honestly, and package inference — then defend design choices.

**Outcomes**
- Pick an env whose difficulty matches your compute and algorithm maturity
- Design ablations that isolate *one* hypothesis each
- Follow an evaluation protocol (seeds, metrics, baselines) that would survive peer review
- Export a trained policy for inference / demo
- Answer design/defense questions under time pressure

**Estimated time:** 15–40 hours (project-sized)

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** (TOC / navigator) |
| [theory/01_choosing_an_env.md](./theory/01_choosing_an_env.md) | Scope, difficulty, Gymnasium options |
| [theory/02_experiment_design_and_ablations.md](./theory/02_experiment_design_and_ablations.md) | Hypotheses → ablations |
| [theory/03_evaluation_protocols.md](./theory/03_evaluation_protocols.md) | Seeds, metrics, reporting |
| [theory/04_shipping_inference.md](./theory/04_shipping_inference.md) | Checkpoint → demo |
| [deliverables/DELIVERABLES.md](./deliverables/DELIVERABLES.md) | Definition of done |
| [quizzes/quiz.md](./quizzes/quiz.md) | Design / defense questions |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [Choosing an env](./theory/01_choosing_an_env.md)

## Pass criteria
- All boxes in [`deliverables/DELIVERABLES.md`](./deliverables/DELIVERABLES.md) checked
- At least one ablation with a clear before/after learning curve
- Inference script loads a checkpoint and rolls out without retraining
- You can defend algorithm choice vs an alternative for *your* env

## Related project

End-goal build: [Project 4 — Custom env agent](../../projects/04-custom-env-agent/)

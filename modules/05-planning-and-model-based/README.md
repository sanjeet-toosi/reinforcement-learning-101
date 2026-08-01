# Module 05 — Planning & Model-Based RL

**Goal:** Understand how a learned (or given) model lets an agent **plan** — reuse experience via simulated backups — with tabular Dyna-Q as the concrete algorithm.

**Outcomes**
- Contrast model-free vs model-based learning in one diagram
- Implement tabular Dyna-Q (real + simulated Q-learning updates)
- Explain when planning helps, hurts, or wastes compute
- Write a clear comparison of Q-learning vs Dyna-Q sample efficiency

**Estimated time:** 5–8 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** (TOC / navigator) |
| [theory/01_model_based_intuition.md](./theory/01_model_based_intuition.md) | Models, planning, imagination |
| [theory/02_dyna_architecture.md](./theory/02_dyna_architecture.md) | Dyna-Q loop + pseudocode |
| [theory/03_when_models_help.md](./theory/03_when_models_help.md) | When to plan; failure modes |
| [labs/lab_01_dyna_q.py](./labs/lab_01_dyna_q.py) | Tabular Dyna-Q stub |
| [homework/compare_q_vs_dyna.md](./homework/compare_q_vs_dyna.md) | Written comparison assignment |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [Model-based intuition](./theory/01_model_based_intuition.md)

## Pass criteria
- `lab_01_dyna_q.py` learns a small gridworld faster (in real env steps) than plain Q-learning for \(n>0\) planning steps
- Homework write-up correctly separates *sample efficiency* from *wall-clock* and discusses model error
- Quiz answered without conflating “model” with “neural network”

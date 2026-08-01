# Module 03 — Monte Carlo Methods

**Goal:** Estimate value functions and improve policies from **complete episode returns** — no model \(P\), no bootstrapping.

**Outcomes**
- Implement first-visit MC prediction for \(v_\pi\)
- Contrast first-visit vs every-visit MC
- Run MC control with exploring starts and with ε-soft policies
- Explain ordinary importance sampling at an introductory level
- Debug the usual MC off-by-ones (returns alignment, visit marking)

**Estimated time:** 8–12 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** |
| [theory/](./theory/) | Prediction → FV/EV → ES control → ε-soft → IS intro |
| [labs/lab_01_mc_prediction.py](./labs/lab_01_mc_prediction.py) | First-visit MC prediction |
| [homework/mc_control.py](./homework/mc_control.py) | MC control (ES and/or ε-soft) |
| [mini_project/README.md](./mini_project/README.md) | Blackjack-style or Gridworld MC |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [MC prediction](./theory/01_mc_prediction.md)

## Pass criteria
- MC prediction on a known \(\pi\) approaches DP \(v_\pi\) within noise (plot or numeric check)
- Control learns a policy that beats random on your chosen domain
- You can explain why exploring starts are awkward in Gymnasium and how ε-soft fixes exploration
- Quiz completed closed-book

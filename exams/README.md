# Exams

Closed-book performance checks for this curriculum. Exams are **not tutorials** — take them after you have done the related modules and at least started the linked projects.

Stack context: **PyTorch + Gymnasium**. Core path does not require MuJoCo.

---

## How exams work

1. **Schedule:** Sit each exam after finishing the prerequisite modules (see table). Prefer a timed block (60–90 minutes for exams 01–03; longer for the final).
2. **Closed book:** No notes, no internet, no LLM. A blank scratch page for math is fine.
3. **Format:** Mix of math derivations, conceptual short answers, and “what’s wrong with this code?” items.
4. **Self-grade:** After time is up, open the **Answer key** (`<details>` at the bottom of each exam file) and score yourself honestly.
5. **Remediation:** Any miss maps back to a module — re-read theory, redo the lab, then retake only the weak sections.

---

## Pass thresholds

| Exam | Focus | Pass |
|------|-------|------|
| [exam_01_tabular_rl.md](./exam_01_tabular_rl.md) | DP / MC / TD | **≥ 80%** |
| [exam_02_deep_rl.md](./exam_02_deep_rl.md) | DQN / PG / Actor–Critic | **≥ 80%** |
| [exam_03_ppo_practical.md](./exam_03_ppo_practical.md) | PPO math + debugging | **≥ 80%** |
| [final_exam.md](./final_exam.md) | Capstone defense (oral + written) | See rubric (holistic pass) |

Each of exams 01–03 states total points. Compute  
\(\text{score} = 100 \times \frac{\text{points earned}}{\text{points possible}}\).  
Pass if score \(\ge 80\).

The **final** is a defense: you must explain a trained agent (project) with math + failure modes. Use the rubric; “80% of checklist items strong” is the spirit of a pass.

---

## Prerequisites map

| Exam | Complete first |
|------|----------------|
| 01 Tabular | [Modules 02–04](../modules/02-bellman-and-dp/) · ideally [Project 01](../projects/01-gridworld-mastery/) |
| 02 Deep RL | [Modules 07–09](../modules/07-dqn/) · ideally [Project 02](../projects/02-cartpole-dqn/) underway |
| 03 PPO | [Module 10](../modules/10-ppo/) · ideally [Project 03](../projects/03-continuous-control-ppo/) underway |
| Final | Projects 01–03 done; [Project 04](../projects/04-custom-env-agent/) or [Module 12](../modules/12-capstone/) in progress |

---

## Integrity

Grading yourself only works if you treat a peek at the answer key as a failed attempt. Retake after remediation.

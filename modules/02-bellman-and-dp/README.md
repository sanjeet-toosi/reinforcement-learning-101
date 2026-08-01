# Module 02 — Bellman & Dynamic Programming

**Goal:** Derive Bellman expectation and optimality equations, then implement the classic DP algorithms that solve known finite MDPs exactly (up to numerical tolerance).

**Outcomes**
- Write Bellman expectation equations for \(v_\pi\) and \(q_\pi\)
- Write Bellman optimality equations for \(v_*\) and \(q_*\)
- Implement iterative policy evaluation
- Implement policy iteration (evaluation + improvement)
- Implement value iteration
- Visualize \(v_*\) on Gridworld

**Estimated time:** 8–12 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** |
| [theory/](./theory/) | Expectation → optimality → PE → PI → VI |
| [labs/lab_01_policy_evaluation.py](./labs/lab_01_policy_evaluation.py) | Iterative policy evaluation |
| [homework/value_iteration.py](./homework/value_iteration.py) | Value iteration |
| [homework/policy_iteration.py](./homework/policy_iteration.py) | Policy iteration |
| [mini_project/README.md](./mini_project/README.md) | Heatmap of \(v_*\) |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [Bellman expectation](./theory/01_bellman_expectation.md)

## Pass criteria
- Policy evaluation matches a hand-computed 2–3 state MDP within `1e-4`
- Value iteration and policy iteration agree on \(v_*\) (atol ~1e-3) on Gridworld
- You can sketch a policy improvement proof idea without notes
- Quiz completed closed-book

# Module 01 — MDPs & Returns

**This is the foundation module.** Everything later — DP, MC, TD, DQN, policy gradients — is machinery for optimizing behavior inside an MDP.

**Goal:** Formalize sequential decision problems as MDPs and become fluent with returns, discounting, policies, and value functions.

**Outcomes**
- Write the MDP tuple \(\langle \mathcal{S},\mathcal{A},P,R,\gamma\rangle\) for a concrete task
- Distinguish episodic vs continuing problems and handle terminals correctly
- Compute discounted returns \(G_t\) from a reward sequence (forward and backward)
- Define \(v_\pi\), \(q_\pi\), and the relationship \(v_\pi(s)=\sum_a\pi(a|s)q_\pi(s,a)\)
- Implement a tiny Gridworld with explicit \(P\) and \(R\)

**Estimated time:** 6–10 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** (navigate all lessons) |
| [theory/](./theory/) | RL problem → MDP → episodic/continuing → returns → values |
| [labs/lab_01_gridworld_mdp.py](./labs/lab_01_gridworld_mdp.py) | Stub Gridworld with \(P\), \(R\) |
| [exercises/01_compute_returns.py](./exercises/01_compute_returns.py) | Discounted returns \(G_t\) |
| [homework/policy_rollouts.py](./homework/policy_rollouts.py) | Roll out \(\pi\) and summarize returns |
| [mini_project/README.md](./mini_project/README.md) | Episodic vs continuing comparison |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [RL problem statement](./theory/01_rl_problem_statement.md)

## Pass criteria
- You can explain \(G_t\) and \(\gamma\) with a numeric example on a whiteboard
- Lab builds a valid \(P\) (rows sum to 1) and reward structure for Gridworld
- Homework prints mean ± stderr of returns for at least two policies
- Quiz answered without looking up definitions

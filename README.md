# rl-101

**Learn Reinforcement Learning from first principles through modern deep RL — Sutton & Barto foundations to DQN, policy gradients, Actor–Critic, and PPO.**

This is a project-based curriculum: theory → labs → homework → mini-projects → capstones.  
When you finish, you will not merely *watch* RL tutorials — you will be able to **derive, implement, debug, and ship agents** in Gymnasium environments.

Stack: **PyTorch + Gymnasium only**. No MuJoCo required for the core path.

---

## What you will be able to do

| Skill | Where you practice it |
|-------|------------------------|
| Formalize problems as MDPs (states, actions, returns, \(\gamma\)) | [Module 01](./modules/01-mdps-and-returns/) |
| Solve known MDPs with DP (policy / value iteration) | [Module 02](./modules/02-bellman-and-dp/) → [Project 1](./projects/01-gridworld-mastery/) |
| Implement MC, SARSA, Q-learning from scratch (tabular) | [Modules 03–04](./modules/03-monte-carlo/) → [Project 1](./projects/01-gridworld-mastery/) |
| Train a stable DQN (replay + target net) on CartPole | [Module 07](./modules/07-dqn/) → [Project 2](./projects/02-cartpole-dqn/) |
| Derive and implement REINFORCE → Actor–Critic → PPO | [Modules 08–10](./modules/08-policy-gradients/) → [Project 3](./projects/03-continuous-control-ppo/) |
| Design a custom Gymnasium env and train an agent | [Module 12](./modules/12-capstone/) → [Project 4](./projects/04-custom-env-agent/) |
| Pass RL interview / exam questions with math + code | [Exams](./exams/) · [Interviews](./interviews/) |

---

## How to use this repo

1. Start at **Module 00** — do not skip if NumPy / PyTorch / expectations are rusty.
2. Inside each module open **`theory.md`** (the theory hub). It is a table of contents into `theory/` lessons — full math, diagrams, mental models, and examples so you can self-teach without other courses.
3. Then: exercises/labs → homework → quiz → mini-project (when present).
4. Ship the **end-goal projects** as you unlock the required modules.
5. Treat exams as closed-book performance checks, not tutorials.

```text
MDPs / Returns / Bellman
  → Dynamic Programming
  → Monte Carlo
  → Temporal Difference (TD, SARSA, Q-learning)
  → Function Approximation
  → Deep Q-Networks
  → Policy Gradients
  → Actor–Critic / A2C
  → PPO (and friends)
  → Exploration, Off-policy, Offline RL (advanced)
  → Capstone: train an agent in a real env
```

**Pedagogy rule:** implement tabular methods before neural nets; implement REINFORCE before PPO. Every deep method must map back to Bellman / policy-gradient math.

---

## Theory libraries (self-teach)

Each module’s `theory.md` is a **navigator**. Deep lessons live in `theory/`.

| Module | Theory hub | What the lessons cover |
|--------|------------|------------------------|
| 00 | [theory.md](./modules/00-prerequisites/theory.md) | NumPy, PyTorch, probability, expectations, gradients, Markov chains |
| 01 | [theory.md](./modules/01-mdps-and-returns/theory.md) | States/actions/rewards, episodic vs continuing, \(G_t\), \(\gamma\), policies |
| 02 | [theory.md](./modules/02-bellman-and-dp/theory.md) | Bellman expectation/optimality, PE/PI, value & policy iteration |
| 03 | [theory.md](./modules/03-monte-carlo/theory.md) | MC prediction/control, exploring starts, importance sampling intro |
| 04 | [theory.md](./modules/04-td-learning/theory.md) | TD(0), n-step, SARSA, Q-learning, Expected SARSA; bias/variance |
| 05 | [theory.md](./modules/05-planning-and-model-based/theory.md) | Dyna-style planning; when models help |
| 06 | [theory.md](./modules/06-function-approximation/theory.md) | Linear FA, features, deadly triad, replay motivation |
| 07 | [theory.md](./modules/07-dqn/theory.md) | Replay buffer, target network, DQN loss, CartPole/Atari loop |
| 08 | [theory.md](./modules/08-policy-gradients/theory.md) | Likelihood ratio, REINFORCE, baseline, entropy bonus |
| 09 | [theory.md](./modules/09-actor-critic/theory.md) | Advantage, A2C-style joint learning |
| 10 | [theory.md](./modules/10-ppo/theory.md) | Surrogate objective, clipping, GAE, training checklist |
| 11 | [theory.md](./modules/11-exploration-and-offline/theory.md) | Exploration strategies; offline RL & distributional shift |
| 12 | [theory.md](./modules/12-capstone/theory.md) | Env choice, ablations, evaluation, shipping inference |

---

## Curriculum map (navigate by module)

| Module | Topic | You build / practice | Start here |
|--------|-------|----------------------|------------|
| **00** | Prerequisites | Expectations, gradients, tiny PyTorch agents | [modules/00-prerequisites](./modules/00-prerequisites/) |
| **01** | MDPs & returns | Gridworld MDP; compute returns from trajectories | [modules/01-mdps-and-returns](./modules/01-mdps-and-returns/) |
| **02** | Bellman & DP | Policy evaluation, value/policy iteration | [modules/02-bellman-and-dp](./modules/02-bellman-and-dp/) |
| **03** | Monte Carlo | First-visit MC prediction & control | [modules/03-monte-carlo](./modules/03-monte-carlo/) |
| **04** | TD learning | TD(0), SARSA, Q-learning on Gridworld/Cliff | [modules/04-td-learning](./modules/04-td-learning/) |
| **05** | Planning / model-based | Dyna-Q with a learned tabular model | [modules/05-planning-and-model-based](./modules/05-planning-and-model-based/) |
| **06** | Function approximation | Linear FA Q-learning; see deadly triad | [modules/06-function-approximation](./modules/06-function-approximation/) |
| **07** | DQN | Replay + target net; train CartPole | [modules/07-dqn](./modules/07-dqn/) |
| **08** | Policy gradients | REINFORCE (+ baseline) on CartPole | [modules/08-policy-gradients](./modules/08-policy-gradients/) |
| **09** | Actor–Critic | A2C-style advantage actor–critic | [modules/09-actor-critic](./modules/09-actor-critic/) |
| **10** | PPO | Clipped surrogate + GAE on Pendulum | [modules/10-ppo](./modules/10-ppo/) |
| **11** | Exploration & offline | ε-greedy / UCB / noise; offline pitfalls | [modules/11-exploration-and-offline](./modules/11-exploration-and-offline/) |
| **12** | Capstone | Full train → ablate → evaluate → ship | [modules/12-capstone](./modules/12-capstone/) |

---

## End-goal projects

| # | Project | Outcome | Folder |
|---|---------|---------|--------|
| 1 | **Gridworld mastery** | DP + MC + TD agents; value-function plots | [projects/01-gridworld-mastery](./projects/01-gridworld-mastery/) |
| 2 | **CartPole DQN** | Stable training curves (+ optional gif) | [projects/02-cartpole-dqn](./projects/02-cartpole-dqn/) |
| 3 | **Continuous control PPO** | Pendulum (HalfCheetah-scale optional; compute-aware) | [projects/03-continuous-control-ppo](./projects/03-continuous-control-ppo/) |
| 4 | **Custom env agent** | Design a small Gymnasium env + train an agent | [projects/04-custom-env-agent](./projects/04-custom-env-agent/) |

---

## Module file index

Quick links into the concrete files you will edit.

### [Module 00 — Prerequisites](./modules/00-prerequisites/)

| File | Role |
|------|------|
| [theory.md](./modules/00-prerequisites/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/00-prerequisites/theory/) |
| [exercises/01_expectations.py](./modules/00-prerequisites/exercises/01_expectations.py) | Compute expectations from samples |
| [exercises/02_gradients_pytorch.py](./modules/00-prerequisites/exercises/02_gradients_pytorch.py) | Autograd warm-up |
| [labs/lab_01_markov_chain.py](./modules/00-prerequisites/labs/lab_01_markov_chain.py) | Simulate a tiny Markov chain |
| [quizzes/quiz.md](./modules/00-prerequisites/quizzes/quiz.md) | Probability, gradients, Markov |

### [Module 01 — MDPs & Returns](./modules/01-mdps-and-returns/)

| File | Role |
|------|------|
| [theory.md](./modules/01-mdps-and-returns/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/01-mdps-and-returns/theory/) |
| [labs/lab_01_gridworld_mdp.py](./modules/01-mdps-and-returns/labs/lab_01_gridworld_mdp.py) | Build a tiny Gridworld MDP |
| [exercises/01_compute_returns.py](./modules/01-mdps-and-returns/exercises/01_compute_returns.py) | Discounted returns \(G_t\) |
| [homework/policy_rollouts.py](./modules/01-mdps-and-returns/homework/policy_rollouts.py) | Roll out \(\pi\) and plot returns |
| [mini_project/README.md](./modules/01-mdps-and-returns/mini_project/README.md) | Episodic vs continuing comparison |
| [quizzes/quiz.md](./modules/01-mdps-and-returns/quizzes/quiz.md) | MDP fundamentals |

### [Module 02 — Bellman & DP](./modules/02-bellman-and-dp/)

| File | Role |
|------|------|
| [theory.md](./modules/02-bellman-and-dp/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/02-bellman-and-dp/theory/) |
| [labs/lab_01_policy_evaluation.py](./modules/02-bellman-and-dp/labs/lab_01_policy_evaluation.py) | Iterative policy evaluation |
| [homework/value_iteration.py](./modules/02-bellman-and-dp/homework/value_iteration.py) | Value iteration |
| [homework/policy_iteration.py](./modules/02-bellman-and-dp/homework/policy_iteration.py) | Policy iteration |
| [mini_project/README.md](./modules/02-bellman-and-dp/mini_project/README.md) | Heatmap \(v_*\) on Gridworld |
| [quizzes/quiz.md](./modules/02-bellman-and-dp/quizzes/quiz.md) | Bellman & DP |

### [Module 03 — Monte Carlo](./modules/03-monte-carlo/)

| File | Role |
|------|------|
| [theory.md](./modules/03-monte-carlo/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/03-monte-carlo/theory/) |
| [labs/lab_01_mc_prediction.py](./modules/03-monte-carlo/labs/lab_01_mc_prediction.py) | First-visit MC prediction |
| [homework/mc_control.py](./modules/03-monte-carlo/homework/mc_control.py) | MC control with exploring starts / ε-soft |
| [quizzes/quiz.md](./modules/03-monte-carlo/quizzes/quiz.md) | MC prediction & control |

### [Module 04 — TD Learning](./modules/04-td-learning/)

| File | Role |
|------|------|
| [theory.md](./modules/04-td-learning/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/04-td-learning/theory/) |
| [labs/lab_01_td0.py](./modules/04-td-learning/labs/lab_01_td0.py) | TD(0) prediction |
| [homework/sarsa.py](./modules/04-td-learning/homework/sarsa.py) | On-policy SARSA |
| [homework/q_learning.py](./modules/04-td-learning/homework/q_learning.py) | Off-policy Q-learning |
| [mini_project/README.md](./modules/04-td-learning/mini_project/README.md) | CliffWalking: SARSA vs Q-learning |
| [quizzes/quiz.md](./modules/04-td-learning/quizzes/quiz.md) | TD family |

### [Module 05 — Planning & Model-Based](./modules/05-planning-and-model-based/)

| File | Role |
|------|------|
| [theory.md](./modules/05-planning-and-model-based/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/05-planning-and-model-based/theory/) |
| [labs/lab_01_dyna_q.py](./modules/05-planning-and-model-based/labs/lab_01_dyna_q.py) | Tabular Dyna-Q |
| [quizzes/quiz.md](./modules/05-planning-and-model-based/quizzes/quiz.md) | Planning intuition |

### [Module 06 — Function Approximation](./modules/06-function-approximation/)

| File | Role |
|------|------|
| [theory.md](./modules/06-function-approximation/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/06-function-approximation/theory/) |
| [labs/lab_01_linear_fa.py](./modules/06-function-approximation/labs/lab_01_linear_fa.py) | Linear FA Q-learning |
| [homework/tile_coding_sketch.py](./modules/06-function-approximation/homework/tile_coding_sketch.py) | Feature / tile-coding sketch |
| [quizzes/quiz.md](./modules/06-function-approximation/quizzes/quiz.md) | FA & deadly triad |

### [Module 07 — DQN](./modules/07-dqn/)

| File | Role |
|------|------|
| [theory.md](./modules/07-dqn/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/07-dqn/theory/) |
| [labs/lab_01_replay_buffer.py](./modules/07-dqn/labs/lab_01_replay_buffer.py) | Replay buffer |
| [homework/dqn_cartpole.py](./modules/07-dqn/homework/dqn_cartpole.py) | Full DQN training loop |
| [mini_project/README.md](./modules/07-dqn/mini_project/README.md) | Ablate target net / replay |
| [quizzes/quiz.md](./modules/07-dqn/quizzes/quiz.md) | DQN mechanics |

### [Module 08 — Policy Gradients](./modules/08-policy-gradients/)

| File | Role |
|------|------|
| [theory.md](./modules/08-policy-gradients/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/08-policy-gradients/theory/) |
| [labs/lab_01_reinforce.py](./modules/08-policy-gradients/labs/lab_01_reinforce.py) | Vanilla REINFORCE |
| [homework/reinforce_baseline.py](./modules/08-policy-gradients/homework/reinforce_baseline.py) | REINFORCE with baseline |
| [quizzes/quiz.md](./modules/08-policy-gradients/quizzes/quiz.md) | Likelihood-ratio PG |

### [Module 09 — Actor–Critic](./modules/09-actor-critic/)

| File | Role |
|------|------|
| [theory.md](./modules/09-actor-critic/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/09-actor-critic/theory/) |
| [labs/lab_01_a2c.py](./modules/09-actor-critic/labs/lab_01_a2c.py) | Advantage actor–critic stub |
| [homework/actor_critic_cartpole.py](./modules/09-actor-critic/homework/actor_critic_cartpole.py) | Joint actor–critic training |
| [quizzes/quiz.md](./modules/09-actor-critic/quizzes/quiz.md) | Advantage & A2C |

### [Module 10 — PPO](./modules/10-ppo/)

| File | Role |
|------|------|
| [theory.md](./modules/10-ppo/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/10-ppo/theory/) |
| [labs/lab_01_gae.py](./modules/10-ppo/labs/lab_01_gae.py) | GAE computation |
| [homework/ppo_pendulum.py](./modules/10-ppo/homework/ppo_pendulum.py) | Clipped PPO on Pendulum |
| [mini_project/README.md](./modules/10-ppo/mini_project/README.md) | Clip / epoch ablations |
| [quizzes/quiz.md](./modules/10-ppo/quizzes/quiz.md) | Surrogate & clipping |

### [Module 11 — Exploration & Offline RL](./modules/11-exploration-and-offline/)

| File | Role |
|------|------|
| [theory.md](./modules/11-exploration-and-offline/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/11-exploration-and-offline/theory/) |
| [labs/lab_01_exploration.py](./modules/11-exploration-and-offline/labs/lab_01_exploration.py) | Compare exploration strategies |
| [homework/offline_shift_demo.py](./modules/11-exploration-and-offline/homework/offline_shift_demo.py) | Toy distributional-shift demo |
| [quizzes/quiz.md](./modules/11-exploration-and-offline/quizzes/quiz.md) | Exploration & offline pitfalls |

### [Module 12 — Capstone](./modules/12-capstone/)

| File | Role |
|------|------|
| [theory.md](./modules/12-capstone/theory.md) | **Theory hub** → lessons in [`theory/`](./modules/12-capstone/theory/) |
| [deliverables/DELIVERABLES.md](./modules/12-capstone/deliverables/DELIVERABLES.md) | Definition of done |
| Report + code | Your chosen env, ablations, eval, inference demo |

---

## Exams & interviews

| Resource | Link |
|----------|------|
| Exam board | [exams/](./exams/) |
| Exam 1 — Tabular RL (DP / MC / TD) | [exam_01_tabular_rl.md](./exams/exam_01_tabular_rl.md) |
| Exam 2 — Deep RL (DQN / PG / AC) | [exam_02_deep_rl.md](./exams/exam_02_deep_rl.md) |
| Exam 3 — PPO & practical training | [exam_03_ppo_practical.md](./exams/exam_03_ppo_practical.md) |
| Final — Capstone defense | [final_exam.md](./exams/final_exam.md) |
| Mock interview bank | [interviews/mock_questions.md](./interviews/mock_questions.md) |

---

## Recommended learning order

1. Sutton & Barto *Reinforcement Learning: An Introduction* (2nd ed.) — use as companion, not a prerequisite course
2. [Module 00](./modules/00-prerequisites/) → [01](./modules/01-mdps-and-returns/) → [02](./modules/02-bellman-and-dp/)
3. Sampling methods: [03](./modules/03-monte-carlo/) → [04](./modules/04-td-learning/) → [05](./modules/05-planning-and-model-based/)
4. Ship [Project 1 — Gridworld mastery](./projects/01-gridworld-mastery/)
5. Approximation → DQN: [06](./modules/06-function-approximation/) → [07](./modules/07-dqn/) → [Project 2](./projects/02-cartpole-dqn/)
6. Policy side: [08](./modules/08-policy-gradients/) → [09](./modules/09-actor-critic/) → [10](./modules/10-ppo/) → [Project 3](./projects/03-continuous-control-ppo/)
7. Advanced concepts: [11](./modules/11-exploration-and-offline/)
8. Capstone + custom env: [12](./modules/12-capstone/) → [Project 4](./projects/04-custom-env-agent/)
9. Closed-book [exams](./exams/) and [interview drills](./interviews/)

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Repository layout

```text
reinforcement-learning-101/
├── README.md                 ← you are here (curriculum hub)
├── requirements.txt          ← PyTorch + Gymnasium
├── modules/                  ← 00–12 teaching units
├── projects/                 ← four end-goal builds
├── exams/                    ← performance checks
└── interviews/               ← mock interview prompts
```

---

## References

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.) — canonical foundations
- Mnih et al., *Playing Atari with Deep Reinforcement Learning* / DQN Nature paper
- Sutton et al., *Policy Gradient Methods*; Williams, REINFORCE
- Schulman et al., *Proximal Policy Optimization Algorithms* (PPO); GAE
- Haarnoja et al., Soft Actor–Critic (optional advanced reading)
- [Farama Gymnasium](https://gymnasium.farama.org/) — environment API used throughout

---

**Tutor's note:** Do not rush to PPO. If Bellman equations and TD targets are fuzzy, deep RL will feel like a bag of tricks instead of engineering. Master Modules 01–04 first — everything after is scaling those ideas with function approximators and better estimators.

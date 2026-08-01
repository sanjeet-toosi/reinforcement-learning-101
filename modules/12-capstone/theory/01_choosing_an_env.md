# Lesson 1 — Choosing an Environment

← [Theory hub](../theory.md) · Next → [Experiment design & ablations](./02_experiment_design_and_ablations.md)

---

## Learning objectives

- Pick an env that matches your algorithm, compute budget, and learning goals
- Prefer Gymnasium envs that need **no MuJoCo** for the core path
- Write a one-sentence success criterion before training

---

## Decision factors

| Factor | Questions |
|--------|-----------|
| Action space | Discrete (DQN/REINFORCE) vs continuous (PPO/Gaussian)? |
| Horizon | Short episodes (CartPole) vs long/sparse? |
| Obs | Vectors OK; pixels need CNN time |
| Stochasticity | Deterministic enough to debug? |
| Compute | Can you run ≥3 seeds overnight? |

**Recommended menu (no MuJoCo):**

- `CartPole-v1` — discrete, fast sanity
- `Acrobot-v1` / `MountainCar-v0` — harder discrete
- `Pendulum-v1` — continuous, PPO homework scale
- Custom tiny Gymnasium env — Project 4

```mermaid
flowchart TB
  G[Goal] --> A{Action space?}
  A -->|discrete| D[DQN or AC]
  A -->|continuous| C[PPO]
  D --> S[Success metric]
  C --> S
```

---

## Success criterion examples

- “CartPole: mean eval return ≥ 475 over 20 episodes, 3/5 seeds.”
- “Pendulum: mean return ≥ −300 within 200 PPO iters.”
- “Custom env: agent reaches goal ≥ 80% of eval episodes.”

---

## Where this shows up in code

```python
env = gym.make("Pendulum-v1")
assert isinstance(env.action_space, gym.spaces.Box)
```

Document env id, version, wrappers (`ClipAction`, reward scale) in your report.

---

## Check yourself

1. Why is Pendulum a better PPO demo than CartPole?
2. Name two no-MuJoCo continuous options/thoughts for this course.
3. What must you write before training?

<details>
<summary>Answers</summary>

1. Continuous torque control matches Gaussian policies; CartPole is discrete/easy.  
2. Pendulum-v1; a custom `Box` action env you design.  
3. A concrete success metric / definition of done.

</details>

---

## What’s next

Lesson 2 — design ablations that prove *why* something worked.

Next → [Experiment design & ablations](./02_experiment_design_and_ablations.md)

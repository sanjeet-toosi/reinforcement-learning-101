# Interviews

Practice for RL research / applied ML interviews using this curriculum’s scope: **MDPs → tabular methods → DQN → policy gradients → Actor–Critic → PPO**, plus debugging.

Stack assumptions match the course: **PyTorch + Gymnasium**; Pendulum-level continuous control is enough — MuJoCo locomotion is a plus, not required.

---

## How to use

1. Open [mock_questions.md](./mock_questions.md).
2. Answer **out loud** with a 2-minute timer per question (whiteboard optional).
3. Only then expand `<details>` for the model answer.
4. Tag misses by topic and revisit the linked module.

| Band | Map to modules / projects |
|------|---------------------------|
| MDPs & returns | [01](../modules/01-mdps-and-returns/) |
| DP / MC / TD | [02–04](../modules/02-bellman-and-dp/) · [Project 01](../projects/01-gridworld-mastery/) |
| DQN | [07](../modules/07-dqn/) · [Project 02](../projects/02-cartpole-dqn/) |
| PG / AC / PPO | [08–10](../modules/08-policy-gradients/) · [Project 03](../projects/03-continuous-control-ppo/) |
| Debugging & systems | All projects · [exams](../exams/) |

---

## Interview mindset (mentor notes)

- Start from the **objective** and **update rule**, then mention engineering stabilizers (replay, targets, clipping).
- Say what is **on-policy vs off-policy** before discussing sample reuse.
- Prefer “here’s what I’d log” over vague “I’d tune hyperparameters.”
- If you used a hack in a project, say so — interviewers reward calibrated honesty.

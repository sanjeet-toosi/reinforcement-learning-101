# Theory Hub — Module 07: DQN

This hub is your **table of contents**. Read the lessons in order. DQN is where Modules 04–06 become a shippable deep agent.

**Self-teach rule:** After each lesson, answer the “Check yourself” questions without scrolling up. You should be able to write the DQN target

\[
y = r + \gamma \max_{a'} Q_{\theta^-}(s',a')
\]

(with \(y=r\) at termination) and know why \(\theta^-\) and replay exist.

---

## Mental model for the whole module

```text
Tabular Q-learning
  + neural Q_θ(s) → all actions   (FA)
  + sample minibatches from replay  (decorrelate / reuse)
  + bootstrap from a lagging θ⁻     (stabilize targets)
  = DQN
```

CartPole is the teaching env (vector state). Atari adds CNN + frame stack — same loss.

---

## Architecture overview

```mermaid
flowchart TB
  ENV["Gymnasium env"] --> BUF["Replay buffer"]
  BUF --> BATCH["minibatch"]
  BATCH --> Q["Q_θ (online)"]
  BATCH --> QT["Q_{θ⁻} (target, frozen)"]
  Q --> LOSS["MSE / Huber( Q_θ(s,a) , y )"]
  QT --> Y["y = r + γ max Q_{θ⁻}(s',·) · (1-done)"]
  Y --> LOSS
  LOSS --> OPT["Adam step on θ"]
  OPT -->|every C steps| SYNC["θ⁻ ← θ"]
```

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [From Q-learning to DQN](./theory/01_from_qlearning_to_dqn.md) | Conceptual bridge | 35–45 min |
| 2 | [Replay buffer](./theory/02_replay_buffer.md) | Circular buffer API | 40–50 min |
| 3 | [Target network](./theory/03_target_network.md) | Hard sync / soft update | 40–50 min |
| 4 | [DQN loss math](./theory/04_dqn_loss_math.md) | \(y\), detach, masks | 45–60 min |
| 5 | [Training loop (CartPole)](./theory/05_training_loop_cartpole.md) | End-to-end checklist | 45–60 min |
| 6 | [Common DQN bugs](./theory/06_common_dqn_bugs.md) | Debug like a mentor | 40–50 min |

---

## Master equations

Online network \(Q_\theta\), target network \(Q_{\theta^-}\):

\[
y =
\begin{cases}
r & \text{if } s' \text{ terminal}\\
r + \gamma \max_{a'} Q_{\theta^-}(s', a') & \text{otherwise}
\end{cases}
\]

\[
L(\theta) = \mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\Big[\big(y - Q_\theta(s,a)\big)^2\Big]
\]

\(\theta^-\) updated every \(C\) steps: \(\theta^- \leftarrow \theta\) (hard sync), or soft \(\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-\).

---

## Done when

- [`labs/lab_01_replay_buffer.py`](./labs/lab_01_replay_buffer.py) works
- [`homework/dqn_cartpole.py`](./homework/dqn_cartpole.py) trains
- [Mini-project ablations](./mini_project/README.md) completed
- [Quiz](./quizzes/quiz.md) feels like review

**Next module:** [08 — Policy Gradients](../08-policy-gradients/theory.md)

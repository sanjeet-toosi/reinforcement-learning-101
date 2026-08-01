# Theory Hub — Module 00: Prerequisites

This hub is your **table of contents**. Read the lessons in order. You should not need another course to start Module 01 after this.

**Self-teach rule:** After each lesson, answer the “Check yourself” questions without scrolling up. If you cannot, re-read that section only.

---

## Mental model for the whole module

```text
Arrays / tensors (shape discipline)
   → Random variables & expectations (what “average return” means)
   → Gradients / autograd (how we optimize policies & value nets)
   → Markov chains (memoryless transitions — MDP without rewards yet)
   → PyTorch habits for RL (policies, batches of trajectories)
```

Reinforcement learning is **decision-making under uncertainty over time**.  
Before MDPs, you need fluency with *numbers laid out in arrays*, *averages of random outcomes*, and *how parameters move when a scalar loss changes*.

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [NumPy & shapes](./theory/01_numpy_and_shapes.md) | Axes, broadcasting, indexing; RL array layout | 35–45 min |
| 2 | [Probability & expectations](./theory/02_probability_and_expectations.md) | \(\mathbb{E}[X]\), sample means, variance intuition | 45–60 min |
| 3 | [Gradients & autograd](./theory/03_gradients_and_autograd.md) | Chain rule, `.grad`, `zero_grad`, common bugs | 45–60 min |
| 4 | [Markov chains intuition](./theory/04_markov_chains_intuition.md) | Transition matrix \(P\), occupancy, stationarity | 40–50 min |
| 5 | [PyTorch for RL](./theory/05_pytorch_for_rl.md) | Policies as modules, log-probs, trajectory batches | 35–45 min |

---

## Architecture preview (where this shows up in RL)

```mermaid
flowchart LR
  obs[Observation / state] --> pi[Policy π_θ]
  pi --> a[Action]
  a --> env[Env transition]
  env --> r[Reward]
  r --> G[Return / advantage]
  G --> loss[Loss / objective]
  loss --> ag[Autograd]
  ag --> opt[Optimizer step on θ]
```

Every later module reuses this loop. Module 00 makes each arrow less mysterious.

---

## Done when

- You can implement [`exercises/01_expectations.py`](./exercises/01_expectations.py) and [`exercises/02_gradients_pytorch.py`](./exercises/02_gradients_pytorch.py)
- You can finish [`labs/lab_01_markov_chain.py`](./labs/lab_01_markov_chain.py)
- You can explain, without notes: expectation, sample mean, autograd, Markov property, transition matrix
- [Quiz](./quizzes/quiz.md) feels easy, not mysterious

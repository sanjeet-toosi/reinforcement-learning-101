# Module 00 — Prerequisites

**Goal:** Confirm you can think in arrays/tensors, compute expectations, take gradients with autograd, and reason about Markov chains — the scaffolding every RL algorithm rests on.

**Outcomes**
- Track shapes through NumPy / PyTorch ops without guessing
- Compute expectations from distributions and from samples
- Use `loss.backward()` correctly (`zero_grad`, `.grad`, common pitfalls)
- Simulate a tiny Markov chain and estimate a stationary distribution
- Write a small `nn.Module` policy / value stub ready for later modules

**Estimated time:** 4–7 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** (navigate all lessons) |
| [theory/](./theory/) | Self-teach lessons: NumPy → probability → gradients → Markov → PyTorch for RL |
| [exercises/01_expectations.py](./exercises/01_expectations.py) | Expectations from pmf and samples |
| [exercises/02_gradients_pytorch.py](./exercises/02_gradients_pytorch.py) | Autograd warm-up |
| [labs/lab_01_markov_chain.py](./labs/lab_01_markov_chain.py) | Simulate a tiny Markov chain |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [NumPy & shapes](./theory/01_numpy_and_shapes.md)

## Pass criteria
- Exercises run and match the provided smoke-test checks (atol ~1e-5 where applicable)
- Lab prints a plausible empirical occupancy that matches the closed-form stationary distribution
- Quiz answered without looking up definitions

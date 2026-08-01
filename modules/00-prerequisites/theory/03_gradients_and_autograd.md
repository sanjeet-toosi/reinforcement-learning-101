# Lesson 3 — Gradients & Autograd

← [Probability & expectations](./02_probability_and_expectations.md) · [Hub](../theory.md) · Next → [Markov chains](./04_markov_chains_intuition.md)

---

## Learning objectives

- Interpret \(\nabla_\theta L(\theta)\) as the direction of steepest ascent of \(L\)
- Trace a tiny computation graph and apply the chain rule
- Use PyTorch autograd: `backward`, `.grad`, `zero_grad`, `torch.no_grad`
- Recognize RL-specific pitfalls (differentiating through sampling, forgotten `zero_grad`)

---

## Real-world analogy

You stand on a foggy hill (parameter space). The **gradient** of height \(L\) points uphill. Gradient **descent** on a loss steps **opposite** the gradient:

\[
\theta \leftarrow \theta - \alpha\, \nabla_\theta L(\theta)
\]

Training a neural policy or value network is repeated tiny downhill steps on a scalar objective.

---

## Gradient definition

For \(L: \mathbb{R}^d \to \mathbb{R}\),

\[
\nabla_\theta L =
\begin{bmatrix}
\partial L/\partial \theta_1 \\
\vdots \\
\partial L/\partial \theta_d
\end{bmatrix}
\]

Directional derivative in unit direction \(u\): \(\nabla L \cdot u\).  
Steepest ascent direction: \(u \propto \nabla L\).

For vector-valued \(f\), the **Jacobian** stacks partials; reverse-mode AD (autograd) efficiently computes \(v^\top J\) for a scalar loss (\(v=1\)).

---

## Chain rule on a graph

Suppose

\[
z = \theta^2, \quad L = (z - 1)^2.
\]

Then

\[
\frac{\partial L}{\partial \theta} = \frac{\partial L}{\partial z}\cdot\frac{\partial z}{\partial \theta}
= 2(z-1)\cdot 2\theta.
\]

```mermaid
flowchart LR
  theta[θ] --> z[z = θ²]
  z --> L["L = (z−1)²"]
```

PyTorch records this graph when `requires_grad=True`, then `L.backward()` deposits \(\partial L/\partial\theta\) into `theta.grad`.

---

## Autograd in PyTorch — minimal loop

```python
import torch

theta = torch.tensor(2.0, requires_grad=True)
z = theta ** 2
L = (z - 1) ** 2
L.backward()
print(theta.grad)  # dL/dtheta

# Next step MUST clear grads or they accumulate:
theta.grad.zero_()
```

Training pattern:

```python
optimizer.zero_grad()
loss = compute_loss(...)
loss.backward()
optimizer.step()
```

### Why `zero_grad`?

`.grad` **accumulates** by default (useful for gradient accumulation over micro-batches). Forgetting `zero_grad` → updates use sum of old + new grads → learning looks “exploding” or unstable.

---

## Shapes of gradients

If `loss` is scalar and `W` has shape `(out, in)`, then `W.grad` has the **same shape** as `W`.

| Tensor | Shape | `.grad` shape |
|--------|-------|----------------|
| `logits` | `(B, n_a)` | same, if you backward from a scalar built from them |
| `log_probs` gathered | `(B,)` | same |
| `theta` scalar param | `()` | `()` |

**Non-scalar backward:** `loss.backward()` expects a scalar unless you pass `gradient=` (rare in this course). Always reduce: `loss.mean()` or `.sum()`.

---

## Stop-gradient patterns (critical in RL)

Some tensors should influence the **forward** numbers but not receive gradients:

| Pattern | API | Used in |
|---------|-----|---------|
| Freeze target network | `target_param.copy_(…);` or `torch.no_grad()` updates | DQN |
| Baseline / value as constant | `returns - values.detach()` | REINFORCE with baseline, advantage |
| Bootstrap target | `r + gamma * next_v.detach()` | TD, actor–critic |

```python
advantage = returns - value.detach()  # d(advantage)/d(value_params) = 0
loss = -(log_prob * advantage).mean()
```

If you forget `.detach()`, the value net may get an unintended gradient through the advantage term.

---

## Differentiating through discrete sampling

Sampling \(a \sim \mathrm{Categorical}(\pi_\theta)\) is **not** differentiable w.r.t. \(\theta\) through the integer \(a\).

Two standard fixes (later modules):

1. **Score-function / REINFORCE:** \(\nabla \mathbb{E}_{a\sim\pi}[f(a)] = \mathbb{E}[f(a)\nabla\log\pi(a)]\)
2. **Reparameterization** (continuous): \(a = \mu_\theta + \sigma_\theta \epsilon\), \(\epsilon\sim\mathcal{N}(0,1)\)

```python
dist = torch.distributions.Categorical(logits=logits)
a = dist.sample()                 # no grad through a
log_prob = dist.log_prob(a)       # DOES depend on θ
loss = -(log_prob * advantage.detach()).mean()
```

---

## Worked example — MSE value fit

\[
L(\phi) = \frac{1}{2}\big(v_\phi(s) - G\big)^2
\]

\[
\nabla_\phi L = \big(v_\phi(s) - G\big)\, \nabla_\phi v_\phi(s)
\]

```python
pred = value_net(state)           # shape (,)
loss = 0.5 * (pred - G).pow(2)
loss.backward()                   # value_net parameters get grads
```

---

## Where this shows up in code

| Algorithm | Scalar loss (sketch) |
|-----------|----------------------|
| Fitted value | \((v_\phi(s)-G)^2\) |
| DQN | \((Q_\theta(s,a) - y)^2\), \(y\) bootstrapped with `detach` |
| REINFORCE | \(-\log\pi_\theta(a\|s)\, G\) |
| PPO | clipped surrogate on \(\pi_\theta/\pi_{\mathrm{old}}\) |

Gymnasium never computes gradients — **your** PyTorch graph does, after you build a scalar from trajectory data.

---

## Failure modes / common bugs

1. **Forgot `zero_grad`** — grads accumulate across steps.
2. **Backward twice on same graph** — need `retain_graph=True` or rebuild; usually a logic bug.
3. **In-place ops on tensors needed for grad** — `RuntimeError: a leaf Variable that requires grad…`
4. **Loss not scalar** — `backward()` fails on `(B,)` tensor.
5. **Training under `torch.no_grad()`** — silent zero grads / no graph.
6. **Using `tensor.item()` too early** — detaches from graph; fine for logging, fatal for the loss path.
7. **Integer actions as floats in indexing** — shape/dtype issues before you even hit autograd.

---

## Pseudocode — one SGD step

```text
Input: parameters θ, learning rate α
clear gradients on θ
compute scalar L(θ)          # forward + graph
L.backward()                 # fill θ.grad
θ ← θ − α * θ.grad           # or Adam update
```

---

## Check yourself

1. What does `loss.backward()` write into `param.grad`?
2. Why call `optimizer.zero_grad()` every iteration?
3. Why does `a = dist.sample()` block gradients through \(a\), and what still depends on \(\theta\)?
4. When should you `.detach()` a bootstrap target?

<details>
<summary>Answers</summary>

1. \(\partial L / \partial \mathrm{param}\) (same shape as `param`), accumulated into `.grad`.  
2. Because grads accumulate by default; otherwise you step on summed stale gradients.  
3. Sampling a discrete action is nondifferentiable w.r.t. the integer; `log_prob = log π_θ(a|s)` still depends on \(\theta\).  
4. Whenever the target should be a constant regression target (DQN/TD), so the loss does not push the target network through the bootstrap path unintentionally.

</details>

---

## What’s next

Lesson 4 drops rewards and focuses on **Markov chains** — the transition skeleton of an MDP.

Next → [Markov chains intuition](./04_markov_chains_intuition.md)

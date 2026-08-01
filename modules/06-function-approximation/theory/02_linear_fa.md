# Lesson 2 — Linear Function Approximation

← [Why FA](./01_why_function_approx.md) · [Hub](../theory.md) · Next → [Features & tile coding](./03_features_and_tile_coding.md)

---

## Learning objectives

- Define \(\hat{q}(s,a,w)=w^\top x(s,a)\) and \(\nabla_w \hat{q}=x(s,a)\)
- Derive the **semi-gradient** TD / Q-learning update
- Contrast full gradient (unstable target dependence) with semi-gradient practice
- Map the update onto a NumPy training step

---

## Real-world example

Linear regression for house prices: \(\hat{y}=w^\top x\).  
Linear FA for action values: same math, but \(y\) is a **TD target** that depends on \(w\) (bootstrap) — so we treat the target as fixed when differentiating (**semi-gradient**).

---

## Setup

Feature map \(x:\mathcal{S}\times\mathcal{A}\to\mathbb{R}^d\). Parameters \(w\in\mathbb{R}^d\).

\[
\hat{q}(s,a,w) = w^\top x(s,a) = \sum_{i=1}^{d} w_i\, x_i(s,a)
\]

Gradient (linear case is easy):

\[
\nabla_w \hat{q}(s,a,w) = x(s,a)
\]

Optional: \(\hat{v}(s,w)=w^\top x(s)\) for prediction.

---

## MSE motivation → TD

Idealized supervised goal (not achievable online):

\[
L(w) = \mathbb{E}\big[\big(q_\pi(S,A) - \hat{q}(S,A,w)\big)^2\big]
\]

True \(q_\pi\) unknown → substitute TD target \(U_t\), e.g.

\[
U_t = R_{t+1} + \gamma \max_{a'} \hat{q}(S_{t+1}, a', w) \quad\text{(Q-learning style)}
\]

**Semi-gradient** descent: differentiate only through \(\hat{q}(S,A,w)\), not through \(U_t\):

\[
w \leftarrow w + \alpha \big(U_t - \hat{q}(S_t,A_t,w)\big)\, \nabla_w \hat{q}(S_t,A_t,w)
\]

For linear FA:

\[
\boxed{w \leftarrow w + \alpha\,\delta_t\, x(S_t,A_t), \quad \delta_t = U_t - w^\top x(S_t,A_t)}
\]

```mermaid
flowchart LR
  x["x(S,A)"] --> qhat["Q̂ = wᵀx"]
  U["U = r + γ max Q̂(S',·)  (stop-grad)"] --> delta["δ = U − Q̂"]
  qhat --> delta
  delta --> upd["w ← w + α δ x"]
  x --> upd
```

---

## Why “semi”?

\(U_t\) usually depends on \(w\) via the bootstrap term. A true gradient of \(\tfrac12(U_t-\hat{q})^2\) would include \(\partial U_t/\partial w\) — often harmful / unstable for bootstrapped RL. Ignoring that path is standard **semi-gradient TD**.

In PyTorch DQN you will `detach()` the target network output — same idea.

---

## Algorithm — linear semi-gradient Q-learning

```text
Initialize w = 0 (or small random)
loop episodes:
    S ← start
    while S not terminal:
        A ← ε-greedy w.r.t. Q̂(S,·,w)
        R, S' ← env.step(A)
        U ← R                                 if S' terminal
        U ← R + γ max_a' wᵀ x(S',a')          otherwise
        δ ← U − wᵀ x(S,A)
        w ← w + α δ x(S,A)
        S ← S'
```

---

## On-policy linear TD prediction (stable case)

For \(\hat{v}(s,w)=w^\top x(s)\) with **on-policy** samples and TD(0), linear semi-gradient methods have classical convergence results (under standard assumptions).  
Off-policy + bootstrap + FA → Lesson 4 (deadly triad).

---

## Where this shows up in code

[`labs/lab_01_linear_fa.py`](../labs/lab_01_linear_fa.py):

```python
phi = features(s, a)                 # shape (d,)
q_sa = float(w @ phi)
# target
if terminated:
    u = r
else:
    q_next = max(float(w @ features(s_next, a_)) for a_ in range(n_actions))
    u = r + gamma * q_next
delta = u - q_sa
w += alpha * delta * phi
```

---

## Failure modes

| Bug | Symptom |
|-----|---------|
| Differentiate through target (no stop-grad) | Unstable / wrong updates |
| Feature vector not same dim as \(w\) | Shape errors |
| Huge feature magnitudes, no α tune | Exploding \(w\) |
| \(\gamma=1\) + long episodes + poor features | Huge bootstrap values |
| ε=0 too early | No coverage; bad fit |

---

## Check yourself

1. Write \(\hat{q}(s,a,w)\) for linear FA.
2. What is \(\nabla_w \hat{q}\) in the linear case?
3. Write the semi-gradient update for \(w\).
4. Why do we treat the TD target as constant w.r.t. \(w\)?

<details>
<summary>Answers</summary>

1. \(w^\top x(s,a)\).  
2. \(x(s,a)\).  
3. \(w\leftarrow w+\alpha\delta x(S,A)\) with \(\delta=U-\hat{q}(S,A,w)\).  
4. Full differentiation through the bootstrap is unstable; semi-gradient is the standard practical/theoretical object for TD.

</details>

---

## What’s next

Where do features \(x(s,a)\) come from? Tile coding.

Next → [Features & tile coding](./03_features_and_tile_coding.md)

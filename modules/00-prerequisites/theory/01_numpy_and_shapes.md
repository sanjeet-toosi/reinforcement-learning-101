# Lesson 1 — NumPy & Shapes

← [Theory hub](../theory.md) · Next → [Probability & expectations](./02_probability_and_expectations.md)

---

## Learning objectives

After this lesson you can:

- Read and predict array shapes through indexing, broadcasting, and reductions
- Choose layouts that match RL objects (states, actions, Q-tables, trajectory batches)
- Name the shape bugs that waste the most time in tabular and deep RL

---

## Real-world analogy

A **spreadsheet** is a 2D array (rows × columns).  
A **stack of spreadsheets** is 3D.  

In RL you constantly ask: “is this row a *state*, a *timestep*, or a *batch item*?”  
Wrong answer → silent wrong averages, or a crash on matmul.

---

## Definition

An **array** (NumPy `ndarray` / PyTorch `Tensor`) is a multi-dimensional block of numbers with:

- a **shape** (tuple of axis lengths)
- a **dtype** (`float64`, `float32`, `int64`, …)
- a contiguous memory layout (C-order by default)

| Rank | Example | Typical RL use |
|------|---------|----------------|
| 0 | scalar `3.14` | a single reward or return |
| 1 | `(n_s,)` | value function \(v(s)\) |
| 2 | `(n_s, n_a)` | action-value \(Q(s,a)\) or transition slice |
| 3 | `(n_s, n_a, n_s)` | full transition tensor \(P(s'|s,a)\) |
| 3+ | `(B, T, …)` | batch of trajectories |

```python
import numpy as np

v = np.zeros(16)                 # (n_s,)
Q = np.zeros((16, 4))            # (n_s, n_a)
P = np.zeros((16, 4, 16))        # (n_s, n_a, n_s')
```

---

## Mental model

```text
Shape  = the “layout of meaning”
Values = the numbers living in that layout
Axis   = one kind of thing you can index over
```

**Rule of thumb:** before writing an expression, write the shape of every intermediate on paper.

```text
Q[s]           → (n_a,)     row for one state
Q[s, a]        → scalar
Q.max(axis=1)  → (n_s,)     greedy values
np.argmax(Q, axis=1) → (n_s,)  greedy policy (as actions)
```

---

## Indexing that matters in RL

### Fancy indexing vs slices

```python
# states visited in an episode: shape (T,)
states = np.array([0, 1, 1, 2])
# Q-values for those states: (T, n_a)
Q[states]          # advanced indexing — copies / gathers rows
Q[states, actions] # gather Q(s_t, a_t) → (T,)
```

Gathering along two axes at once is how you compute \(\sum_t Q(s_t, a_t)\) for TD updates.

### Boolean masks

```python
terminals = np.array([False, False, True])
# zero bootstrap at terminals — common TD bug if you forget this
```

---

## Broadcasting (friend and enemy)

NumPy / PyTorch align axes **from the right** and stretch size-1 dims.

Example: advantages of shape `(T,)` plus log-probs `(T,)` — fine.  
But:

```python
# Q: (n_s, n_a), counts: (n_s,)  — WRONG if you meant per (s,a)
Q + counts          # broadcasts counts across actions → silent bug
Q + counts[:, None] # (n_s, 1) + (n_s, n_a) → correct if per-state bias
```

**Common bug:** subtracting a baseline of shape `(B,)` from returns of shape `(B, T)` without `[:, None]`.

---

## Reductions and which axis

| Goal | Op |
|------|-----|
| Mean return per episode | `returns.mean(axis=-1)` if `returns` is `(B, T)` padded — *or* mean over variable lengths carefully |
| Softmax over actions | `softmax(logits, axis=-1)` for shape `(…, n_a)` |
| Sum of discounted rewards | reduce over time axis only |

Always name the axis:

\[
\mathbb{E}_{a \sim \pi}[Q(s,a)] = \sum_a \pi(a|s)\, Q(s,a)
\]

In code that is a sum over the **action** axis, not the state axis.

```python
# pi: (n_s, n_a), Q: (n_s, n_a)
v = (pi * Q).sum(axis=1)  # (n_s,)
```

---

## Mini math — element count

\[
\mathrm{numel}(x) = \prod_i \mathrm{shape}_i
\]

Reshape is legal only when numel is preserved.  
Reshape that destroys semantic axes (e.g. flattening \(B\) into \(T\)) compiles but **lies**.

---

## Where this shows up in code

| Object | Typical shape | Module |
|--------|---------------|--------|
| Tabular \(v\) | `(n_s,)` | 02 DP, 03 MC |
| Tabular \(Q\) | `(n_s, n_a)` | 03–04 |
| Transitions \(P\) | `(n_s, n_a, n_s)` or dict | 01–02 |
| Episode rewards | `(T,)` | 01 returns |
| Batch of returns | `(B,)` or `(B, T)` | 08–10 PG / PPO |
| Policy logits | `(B, n_a)` or `(B, T, n_a)` | 08+ |

Gymnasium `env.step` returns a **scalar** reward and an observation whose shape is `observation_space.shape` — often `(4,)` for CartPole, image `(H,W,C)` for Atari.

---

## Failure modes / common bugs

1. **Off-by-one on episode arrays** — `rewards` length \(T\), `states` length \(T+1\) (include \(s_T\)). Mixing them silently shifts TD targets.
2. **Integer division / wrong dtype** — counts as `int`, then `returns / counts` truncates in Python 2 style (NumPy promotes, but be explicit: `astype(float)`).
3. **In-place update aliasing** — `Q[:] = Q + …` vs building a new array; in DP you often need a **synchronous** copy.
4. **Assuming row-stochastic without checking** — `P[s,a].sum()` must be 1; floating error accumulates.
5. **Broadcasting a `(n_a,)` vector onto `(n_s, n_a)` the wrong way** — use `None` / `unsqueeze` deliberately.

---

## ASCII map — Gridworld tensors

```text
Grid 4x4 → n_s = 16 states (row-major)

   s:  0  1  2  3
       4  5  6  7
       8  9 10 11
      12 13 14 15

v.shape = (16,)
Q.shape = (16, 4)     actions: 0=↑ 1=→ 2=↓ 3=←
P.shape = (16, 4, 16) P[s,a,s'] = Prob(s'|s,a)
```

---

## Check yourself

1. If \(Q\) has shape `(n_s, n_a)`, what is the shape of `Q.max(axis=1)`?
2. You have `states` `(T,)` and `actions` `(T,)`. How do you get \(Q(s_t,a_t)\) as a length-\(T\) vector?
3. Why is `P` usually 3D for a tabular MDP?
4. Name one silent broadcasting bug involving a baseline.

<details>
<summary>Answers</summary>

1. `(n_s,)` — max over actions per state.  
2. `Q[states, actions]` (NumPy advanced indexing) → shape `(T,)`.  
3. One probability distribution over next states for each pair \((s,a)\): axes = from-state, action, to-state.  
4. Subtracting shape `(B,)` from `(B, T)` without `[:, None]` broadcasts along the wrong axis / errors inconsistently.

</details>

---

## What’s next

Lesson 2 turns arrays of probabilities into **expectations** — the language of returns and value functions.

Next → [Probability & expectations](./02_probability_and_expectations.md)

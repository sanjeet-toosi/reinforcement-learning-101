# Lesson 4 — Markov Chains Intuition

← [Gradients & autograd](./03_gradients_and_autograd.md) · [Hub](../theory.md) · Next → [PyTorch for RL](./05_pytorch_for_rl.md)

---

## Learning objectives

- State the Markov property in plain English and in math
- Represent a finite chain with a row-stochastic matrix \(P\)
- Simulate trajectories and estimate occupancy / stationary distribution
- See an MDP as “Markov chain + actions + rewards” (preview of Module 01)

---

## Real-world analogy

Weather with two moods: **Sunny** / **Rainy**.  
Tomorrow’s weather depends on **today**, not on last week, once today is known. That memoryless claim is the **Markov property**.

In games / robots: “given the full current state, the past trajectory adds no extra information about the future.”

---

## Definition

A stochastic process \(S_0, S_1, S_2, \ldots\) on a state space \(\mathcal{S}\) is a **Markov chain** if for all \(t\),

\[
\boxed{
\Pr(S_{t+1}=s' \mid S_t=s, S_{t-1}=s_{t-1}, \ldots, S_0=s_0)
=
\Pr(S_{t+1}=s' \mid S_t=s)
}
\]

For **time-homogeneous** finite chains, transitions are a matrix \(P \in \mathbb{R}^{n\times n}\):

\[
P_{ss'} = \Pr(S_{t+1}=s' \mid S_t = s)
\]

Each **row** sums to 1 (row-stochastic):

\[
\sum_{s'} P_{ss'} = 1, \quad P_{ss'} \ge 0.
\]

```text
         to →   s0    s1    s2
from ↓
 s0           P00   P01   P02
 s1           P10   P11   P12
 s2           P20   P21   P22

row s = distribution over next states from s
```

---

## Distribution evolution

Let \(\mu_t\) be a **row vector** of state probabilities at time \(t\) (\(\mu_t \in \mathbb{R}^{1\times n}\), \(\sum_s \mu_t(s)=1\)).

\[
\mu_{t+1} = \mu_t P
\]

After \(k\) steps:

\[
\mu_{t+k} = \mu_t P^k
\]

**Stationary distribution** \(\mu\) (when it exists and is unique under irreducibility + aperiodicity):

\[
\mu = \mu P, \qquad \sum_s \mu(s)=1
\]

Intuition: if you start in \(\mu\), you stay distributed as \(\mu\) forever. Long-run fraction of time in \(s\) equals \(\mu(s)\).

```mermaid
flowchart LR
  mu0["μ₀"] -->|×P| mu1["μ₁"] -->|×P| mu2["μ₂"] -->|…| muStar["μ* ≈ stationary"]
```

---

## Worked example — two-state chain

States \(\{0,1\}\):

\[
P = \begin{bmatrix} 0.9 & 0.1 \\ 0.5 & 0.5 \end{bmatrix}
\]

Solve \(\mu P = \mu\), \(\mu_0+\mu_1=1\):

\[
\mu_0 = 0.9\mu_0 + 0.5\mu_1, \quad \mu_1=1-\mu_0
\]

\[
\mu_0 = 0.9\mu_0 + 0.5(1-\mu_0) \Rightarrow 0.6\mu_0 = 0.5 \Rightarrow \mu_0=\frac{5}{6},\;\mu_1=\frac{1}{6}
\]

Simulate many steps; empirical frequencies should approach \((5/6, 1/6)\).

---

## Algorithm — simulate a chain

```text
Input: P (n×n), s0, horizon T
s ← s0
for t = 0 … T-1:
    s ← sample Categorical(row P[s])
    record s
return trajectory
```

NumPy:

```python
def step(P, s, rng):
    return rng.choice(P.shape[1], p=P[s])
```

---

## Occupancy vs one-step transitions

- \(P_{ss'}\): probability of **one step** \(s\to s'\)
- Occupancy / stationary \(\mu(s)\): long-run fraction of **time** in \(s\)

RL adds a policy: the chain on states becomes

\[
P_\pi(s'|s) = \sum_a \pi(a|s)\, P(s'|s,a)
\]

That induced chain’s discounted occupancy appears in policy-gradient theory later.

---

## From chain to MDP (preview)

| Markov chain | MDP |
|--------------|-----|
| states \(S\) | states \(S\) |
| \(P(s'|s)\) | \(P(s'|s,a)\) — action chooses the row |
| (no reward) | reward \(R(s,a,s')\) or \(R(s,a)\) |
| (no choice) | policy \(\pi(a|s)\) |

```text
Markov chain:     s ──P──► s'
MDP:              s ──π──► a ──P──► s' , reward r
```

---

## Where this shows up in code

- Module 00 lab: estimate \(\mu\) by simulation vs solve \(\mu(P-I)=0\)
- Module 01–02: build \(P(s'|s,a)\) for Gridworld; policy evaluation uses \(P_\pi\)
- Exploration analysis: mixing time of \(P_\pi\) affects how fast you visit states

---

## Failure modes / common bugs

1. **Column-stochastic vs row-stochastic mixup** — multiplying \(\mu\) on the wrong side.
2. **Rows not summing to 1** after hand-building \(P\) (float drift or missing sink transitions).
3. **Assuming uniqueness of \(\mu\)** on disconnected / absorbing graphs without checking.
4. **Confusing episode termination with chain absorption** — episodic MDPs often use absorbing terminal states with \(P_{tt}=1\).
5. **Indexing state ids wrong** after reshaping a grid — off-by-one in row-major flatten.

---

## Check yourself

1. State the Markov property in one sentence.
2. What must be true of each row of \(P\)?
3. Write the update for \(\mu_{t+1}\) in matrix form.
4. How does a policy turn MDP transitions into a state-only chain \(P_\pi\)?

<details>
<summary>Answers</summary>

1. The future is independent of the past given the present state.  
2. Nonnegative entries summing to 1 (a distribution over next states).  
3. \(\mu_{t+1}=\mu_t P\).  
4. \(P_\pi(s'|s)=\sum_a \pi(a|s)P(s'|s,a)\).

</details>

---

## What’s next

Lesson 5 packages these ideas into **PyTorch habits** for policies and trajectory batches.

Next → [PyTorch for RL](./05_pytorch_for_rl.md)

# Lesson 2 — The MDP Tuple

← [RL problem](./01_rl_problem_statement.md) · [Hub](../theory.md) · Next → [Episodic vs continuing](./03_episodic_vs_continuing.md)

---

## Learning objectives

- Write a finite MDP as \(\langle \mathcal{S}, \mathcal{A}, P, R, \gamma \rangle\)
- Read and build transition kernels \(P(s'|s,a)\) and reward functions
- Map Gridworld / Gymnasium envs onto the tuple
- Know common notational variants (and not get lost)

---

## Real-world analogy

A board game rulebook specifies: legal positions (**states**), legal moves (**actions**), how the board updates (**transitions**), scoring (**rewards**), and whether future points matter less (**discount**).  
An MDP is that rulebook in math.

---

## Definition

A **Markov Decision Process** is

\[
\boxed{\langle \mathcal{S},\, \mathcal{A},\, P,\, R,\, \gamma \rangle}
\]

| Symbol | Name | Meaning |
|--------|------|---------|
| \(\mathcal{S}\) | state space | finite set \(\{1,\ldots,n_S\}\) in tabular settings |
| \(\mathcal{A}\) | action space | finite \(\{1,\ldots,n_A\}\) or continuous later |
| \(P\) | transitions | \(P(s'|s,a)=\Pr(S_{t+1}=s'\mid S_t=s,A_t=a)\) |
| \(R\) | rewards | \(\mathbb{E}[R_{t+1}\mid S_t=s,A_t=a]\) or \(R(s,a,s')\) |
| \(\gamma\) | discount | \(\gamma \in [0,1]\) (or \([0,1)\) for infinite horizon) |

**Markov + stationary dynamics:** next state and reward depend on \((s,a)\) only, not on \(t\) or earlier history.

---

## Transitions in detail

For finite MDPs, store a 3-tensor:

\[
P \in \mathbb{R}^{n_S \times n_A \times n_S}, \qquad
\sum_{s'} P(s'|s,a) = 1
\]

Deterministic dynamics: \(P(s'|s,a)=\mathbb{1}\{s'=f(s,a)\}\).

```text
Gridworld move "up" from center:
  intended next cell  with prob 1.0   (deterministic textbook grid)
  or slippery: 0.8 intended, 0.1 each side  (stochastic)
```

### Induced chain under a policy

\[
P_\pi(s'|s) = \sum_{a\in\mathcal{A}} \pi(a|s)\, P(s'|s,a)
\]

---

## Rewards in detail

Common forms (all OK if used consistently):

1. **Expected reward of transition:** \(r(s,a)=\sum_{s'}P(s'|s,a)\, r(s,a,s')\)
2. **Random reward** with \(\mathbb{E}[R_{t+1}\mid s,a,s']=r(s,a,s')\)
3. **Reward on entry** to a state (goal \(+1\))

Sutton & Barto often write the four-argument function

\[
p(s',r \mid s,a) = \Pr(S_{t+1}=s', R_{t+1}=r \mid S_t=s, A_t=a)
\]

then

\[
P(s'|s,a)=\sum_r p(s',r|s,a), \quad
r(s,a)=\sum_{s',r} r\, p(s',r|s,a)
\]

In code, beginners usually keep `P[s,a,s']` and `R[s,a]` (expected reward).

---

## Discount \(\gamma\)

\(\gamma\) is part of the **problem definition**, not only a training hyperparameter:

- \(\gamma=0\): myopic — only immediate reward
- \(\gamma \to 1\): long-horizon credit (harder estimation)
- \(\gamma=1\): allowed for **episodic** tasks with guaranteed termination; dangerous for continuing infinite-horizon undiscounted sums

---

## Worked example — tiny chain MDP

States \(\{A,B\}\), actions \(\{\mathrm{Left},\mathrm{Right}\}\).

```text
A --Right--> B   reward +1
B --Left --> A   reward 0
B --Right--> B   reward +1   (stay)
```

Formal sketch:

- \(\mathcal{S}=\{A,B\}\), \(\mathcal{A}=\{\mathrm{L},\mathrm{R}\}\)
- \(P(B|A,\mathrm{R})=1\), \(P(A|B,\mathrm{L})=1\), \(P(B|B,\mathrm{R})=1\), …
- \(r(A,\mathrm{R})=1\), \(r(B,\mathrm{R})=1\), \(r(B,\mathrm{L})=0\)
- Pick \(\gamma=0.9\)

Any ambiguity in \(P\) or \(R\) means you have not finished specifying the MDP.

---

## Gridworld as an MDP

```text
States: cells (or flattened 0…n-1), plus maybe Terminal
Actions: ↑ → ↓ ←
P: move or bump into wall / slip
R: -1 per step, +10 goal, -10 cliff  (design choice!)
γ: e.g. 0.99
```

Absorbing terminal: from `DONE`, all actions stay in `DONE` with reward 0.  
This makes episodic tasks fit the infinite-horizon math cleanly.

```mermaid
flowchart LR
  S0[Start] -->|a| S1[Cell]
  S1 -->|a| S2[Cell]
  S2 -->|a| G[Goal / Terminal]
  G -->|any| G
```

---

## Gymnasium mapping

| MDP idea | Gymnasium |
|----------|-----------|
| \(\mathcal{S}\) / obs space | `env.observation_space` |
| \(\mathcal{A}\) | `env.action_space` |
| \(P,R\) | hidden inside `step` (model-free) |
| episode end | `terminated`, `truncated` |
| \(\gamma\) | chosen by you in the algorithm |

For labs in Modules 01–02 we **expose** \(P\) and \(R\) explicitly so DP is possible.

---

## Where this shows up in code

```python
# Tabular finite MDP interface (this module's lab)
n_s, n_a = ...
P  # shape (n_s, n_a, n_s)
R  # shape (n_s, n_a)  expected reward
gamma = 0.99
```

Policy evaluation (Module 02) needs exactly these objects.

---

## Failure modes / common bugs

1. **Forgetting terminals in \(P\)** — probability “leaks” (row sum ≠ 1).
2. **Reward on wrong index** — \(r_t\) vs \(r_{t+1}\) off-by-one when logging trajectories.
3. **Mutable global `P`** corrupted by in-place experiments.
4. **Same Gridworld, different \(R\)** — comparing algorithms unfairly.
5. **Continuous obs treated as tabular states** — infinite \(\mathcal{S}\); need function approximation (Module 06+).

---

## Pseudocode — validate an MDP tensor

```text
Assert P.shape == (n_s, n_a, n_s)
Assert R.shape == (n_s, n_a)
For all s,a:
    Assert abs(sum_{s'} P[s,a,s'] - 1) < 1e-6
    Assert all P[s,a,:] >= 0
Assert 0 <= gamma <= 1
```

---

## Check yourself

1. List the five components of the MDP tuple.
2. What is the shape of \(P\) for finite \(|\mathcal{S}|=n\), \(|\mathcal{A}|=m\)?
3. Write \(P_\pi(s'|s)\) as a sum.
4. Why is \(\gamma\) part of the problem, not only an optimizer knob?

<details>
<summary>Answers</summary>

1. \(\mathcal{S},\mathcal{A},P,R,\gamma\).  
2. \((n,m,n)\).  
3. \(P_\pi(s'|s)=\sum_a\pi(a|s)P(s'|s,a)\).  
4. It defines which returns (objective) you optimize; changing \(\gamma\) changes the MDP’s goal tradeoff over time.

</details>

---

## What’s next

Lesson 3 clarifies **episodic vs continuing** tasks and how terminals interact with the tuple.

Next → [Episodic vs continuing](./03_episodic_vs_continuing.md)

# Lesson 5 — Policies & Value Functions

← [Returns & discount](./04_returns_and_discount.md) · [Hub](../theory.md) · Next → Module 02

---

## Learning objectives

- Define deterministic and stochastic policies \(\pi\)
- Define \(v_\pi\) and \(q_\pi\) as conditional expected returns
- Relate \(v\) and \(q\) by expectation over actions
- Preview optimality \(v_*\), \(q_*\) and greedy policies

---

## Real-world analogy

A **policy** is your strategy: “in this chess position, I castle 70% of the time.”  
A **value** is your belief about expected match points from a position if you follow that strategy.  
You can improve the strategy by looking at action values (“how good is each move from here?”).

---

## Policies

A **stochastic policy**

\[
\pi(a|s) = \Pr(A_t=a \mid S_t=s)
\]

with \(\sum_a \pi(a|s)=1\), \(\pi(a|s)\ge 0\).

A **deterministic policy** \(\pi:\mathcal{S}\to\mathcal{A}\) is the special case \(\pi(a|s)=\mathbb{1}\{a=\pi(s)\}\).

```text
Tabular π as array:
  pi.shape == (n_s, n_a)   # rows sum to 1

Deterministic π as:
  pi_det.shape == (n_s,)   # action ids
```

---

## State-value function

\[
\boxed{
v_\pi(s) = \mathbb{E}_\pi\big[G_t \mid S_t = s\big]
}
\]

“Expected return if we start in \(s\) (at time \(t\)) and follow \(\pi\) thereafter.”

For finite MDPs with discount \(\gamma<1\) (or episodic), \(v_\pi\) exists and is unique as the solution of Bellman expectation equations (Module 02).

---

## Action-value function

\[
\boxed{
q_\pi(s,a) = \mathbb{E}_\pi\big[G_t \mid S_t = s, A_t = a\big]
}
\]

“Expected return if we take \(a\) in \(s\) **once**, then follow \(\pi\).”

### Bridge identity

\[
v_\pi(s) = \sum_a \pi(a|s)\, q_\pi(s,a)
\]

\[
q_\pi(s,a) = \sum_{s'} P(s'|s,a)\Big(r(s,a,s') + \gamma\, v_\pi(s')\Big)
\]

(using expected rewards \(r(s,a,s')\); forms vary slightly by reward definition).

```mermaid
flowchart TB
  q["qπ(s,a)"] -->|E_a~π| v["vπ(s)"]
  v -->|backup via P,r,γ| q
```

---

## Optimal values (preview)

\[
v_*(s) = \max_\pi v_\pi(s), \qquad
q_*(s,a) = \max_\pi q_\pi(s,a)
\]

There exists a deterministic greedy policy w.r.t. \(q_*\):

\[
\pi_*(s) \in \arg\max_a q_*(s,a)
\]

that is optimal. Module 02 derives Bellman **optimality** equations and DP algorithms to compute these when \(P\) is known.

---

## Estimating values from rollouts (intuition)

Given many episodes under \(\pi\):

- **MC:** average observed \(G_t\) whenever \(S_t=s\) → \(\hat v_\pi(s)\)
- **TD:** bootstrap — next module family

Homework this module: roll out policies and compare empirical mean returns (estimates of \(J(\pi)=\mathbb{E}[G_0]\) under start-state distribution).

---

## Worked micro-example

Two actions in one nonterminal state \(s\), then terminate.

- \(a_1\): reward \(+1\) w.p. 1  
- \(a_2\): reward \(+10\) w.p. 0.1, else \(0\)  
- \(\gamma\) irrelevant (one step)

\[
q(s,a_1)=1, \quad q(s,a_2)=1
\]

For \(\pi(a_1|s)=1\): \(v_\pi(s)=1\).  
Same \(v\) for always \(a_2\). Variance of returns differs enormously — expectation hides risk.

---

## Where this shows up in code

```python
# shapes
v = np.zeros(n_s)            # v_pi
Q = np.zeros((n_s, n_a))     # q_pi
pi = np.ones((n_s, n_a)) / n_a

# consistency check (once Q known):
v_check = (pi * Q).sum(axis=1)
```

Control algorithms improve \(\pi\) using \(Q\) (greedy / ε-greedy).

---

## Failure modes / common bugs

1. **Confusing \(v(s)\) with \(q(s,a)\)** — wrong axis in updates.
2. **Averaging returns without conditioning on \(s\)** — not estimating \(v(s)\).
3. **Evaluating one policy’s \(Q\) while following another** without off-policy correction.
4. **Greedy w.r.t. noisy \(\hat Q\)** too early — premature exploitation.
5. **Saying “optimal policy” without specifying the MDP / \(\gamma\)**.

---

## Algorithm sketch — estimate \(J(\pi)\) by rollouts

```text
Input: env, π, n_episodes, gamma
scores ← []
for ep = 1…n_episodes:
    sample episode under π; compute G_0
    scores.append(G_0)
return mean(scores), stderr(scores)
```

---

## Check yourself

1. Define \(v_\pi(s)\) as an expectation.
2. Define \(q_\pi(s,a)\) as an expectation.
3. Relate \(v_\pi(s)\) to \(q_\pi(s,\cdot)\) and \(\pi\).
4. How do you get a deterministic policy from \(q_*\)?

<details>
<summary>Answers</summary>

1. \(v_\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s]\).  
2. \(q_\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a]\).  
3. \(v_\pi(s)=\sum_a\pi(a|s)q_\pi(s,a)\).  
4. \(\pi_*(s)\in\arg\max_a q_*(s,a)\).

</details>

---

## What’s next

Module 02 turns these definitions into **Bellman equations** and **dynamic programming** algorithms.

→ [`modules/02-bellman-and-dp/`](../../02-bellman-and-dp/)

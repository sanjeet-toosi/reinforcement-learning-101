# Lesson 1 — Bellman Expectation Equations

← [Theory hub](../theory.md) · Next → [Bellman optimality](./02_bellman_optimality.md)

---

## Learning objectives

- Derive the Bellman expectation equation for \(v_\pi\)
- Write the analogous equation for \(q_\pi\)
- Interpret \(T^\pi\) as a contraction mapping (intuition)
- Map every term to NumPy indices on a tabular MDP

---

## Real-world analogy

Your expected lifetime earnings if you follow career strategy \(\pi\) equals:  
**this year’s expected paycheck** + \(\gamma\) × **expected remaining lifetime earnings next year** (still under \(\pi\)).  
That self-consistency is the Bellman expectation equation.

---

## Setup

Finite MDP \(\langle\mathcal{S},\mathcal{A},P,R,\gamma\rangle\), policy \(\pi(a|s)\).  
Use expected rewards \(r(s,a)=\mathbb{E}[R_{t+1}\mid S_t=s,A_t=a]\).  
(If you store \(r(s,a,s')\), fold it into the sum over \(s'\).)

Recall:

\[
v_\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s], \qquad
G_t=R_{t+1}+\gamma G_{t+1}.
\]

---

## Derivation for \(v_\pi\)

\[
\begin{align*}
v_\pi(s)
&= \mathbb{E}_\pi[R_{t+1} + \gamma G_{t+1} \mid S_t=s] \\
&= \sum_a \pi(a|s)\, \mathbb{E}_\pi[R_{t+1} + \gamma G_{t+1} \mid S_t=s, A_t=a] \\
&= \sum_a \pi(a|s)\, \sum_{s'} P(s'|s,a)
   \Big( r(s,a,s') + \gamma\, v_\pi(s') \Big)
\end{align*}
\]

With \(r(s,a)=\sum_{s'}P(s'|s,a)\,r(s,a,s')\):

\[
\boxed{
v_\pi(s)
=
\sum_a \pi(a|s)
\left[
  r(s,a) + \gamma \sum_{s'} P(s'|s,a)\, v_\pi(s')
\right]
}
\]

This is the **Bellman expectation equation** for \(v_\pi\).

---

## Action-value form

\[
\boxed{
q_\pi(s,a)
=
r(s,a) + \gamma \sum_{s'} P(s'|s,a)\,
\sum_{a'} \pi(a'|s')\, q_\pi(s',a')
}
\]

Equivalently:

\[
q_\pi(s,a)= r(s,a) + \gamma \sum_{s'} P(s'|s,a)\, v_\pi(s')
\]

\[
v_\pi(s)=\sum_a \pi(a|s)\, q_\pi(s,a)
\]

```mermaid
flowchart TB
  s["vπ(s)"] --> a["sum_a π(a|s)"]
  a --> backup["r(s,a) + γ E_{s'} vπ(s')"]
  backup --> s
```

---

## Operator view

Define the **Bellman expectation operator** \(T^\pi\) on value vectors \(v\in\mathbb{R}^{|\mathcal{S}|}\):

\[
(T^\pi v)(s)
=
\sum_a \pi(a|s)
\left[
  r(s,a) + \gamma \sum_{s'} P(s'|s,a)\, v(s')
\right]
\]

Then \(v_\pi\) is the unique fixed point (for \(\gamma<1\)):

\[
v_\pi = T^\pi v_\pi
\]

**Contraction:** in \(\|\cdot\|_\infty\),

\[
\|T^\pi v - T^\pi u\|_\infty \le \gamma \|v-u\|_\infty
\]

So iterating \(v_{k+1}=T^\pi v_k\) converges to \(v_\pi\) from any \(v_0\) (Lesson 3).

---

## Matrix form (optional but powerful)

Let \(P_\pi(s'|s)=\sum_a\pi(a|s)P(s'|s,a)\) and \(r_\pi(s)=\sum_a\pi(a|s)r(s,a)\).  
As column vectors:

\[
v_\pi = r_\pi + \gamma P_\pi v_\pi
\quad\Rightarrow\quad
v_\pi = (I - \gamma P_\pi)^{-1} r_\pi
\]

Exact solve is fine for tiny MDPs; iterative methods scale better pedagogically.

---

## Where this shows up in code

```python
# One synchronous backup for all s
V_new = np.zeros(n_s)
for s in range(n_s):
    total = 0.0
    for a in range(n_a):
        # expected reward + γ E[V(s')]
        backup = R[s, a] + gamma * np.dot(P[s, a], V)
        total += pi[s, a] * backup
    V_new[s] = total
```

Vectorized sketch:

```python
# Q_sa = R + γ P @ V  → shape (n_s, n_a)
Q = R + gamma * (P * V[None, None, :]).sum(axis=-1)
V = (pi * Q).sum(axis=1)
```

| Symbol | Code |
|--------|------|
| \(P(s'|s,a)\) | `P[s,a,s']` |
| \(r(s,a)\) | `R[s,a]` |
| \(\pi(a|s)\) | `pi[s,a]` |
| \(v(s)\) | `V[s]` |

---

## Worked example — two states

States \(s\in\{0,1\}\), one action each (policy fixed), \(\gamma=0.9\):

- From 0: reward \(0\), go to 1 w.p. 1  
- From 1: reward \(1\), go to 1 w.p. 1 (absorbing reward every step — or think continuing)

Actually for a clean episodic toy: make 1 terminal with \(r=0\) thereafter; from 0 take action to 1 with reward \(+1\).

\[
v(1)=0, \quad v(0)=1+\gamma v(1)=1
\]

If instead from 1 you get \(+1\) each step forever with stay:

\[
v(1)=1+\gamma v(1)\Rightarrow v(1)=\frac{1}{1-\gamma}
\]

---

## Failure modes / common bugs

1. **Mixing \(r(s,a)\) with \(r(s,a,s')\)** — double-count or drop terms.
2. **Forgetting to multiply by \(\pi(a|s)\)** — evaluating the wrong policy (or the greedy backup by accident).
3. **Using \(v\) and updating in place** incorrectly for synchronous PE — see Lesson 3.
4. **Terminal states** not clamped to 0.
5. **Wrong axis** in `np.dot(P[s,a], V)` — `P[s,a]` must be length `n_s`.

---

## Check yourself

1. Write the Bellman expectation equation for \(v_\pi(s)\).
2. Express \(q_\pi(s,a)\) using \(v_\pi\).
3. What is the fixed-point equation using \(T^\pi\)?
4. Why does \(\gamma<1\) help uniqueness / contraction?

<details>
<summary>Answers</summary>

1. \(v_\pi(s)=\sum_a\pi(a|s)\big[r(s,a)+\gamma\sum_{s'}P(s'|s,a)v_\pi(s')\big]\).  
2. \(q_\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'|s,a)v_\pi(s')\).  
3. \(v_\pi=T^\pi v_\pi\).  
4. \(T^\pi\) is a \(\gamma\)-contraction in \(\|\cdot\|_\infty\), hence a unique fixed point and convergent iteration.

</details>

---

## What’s next

Lesson 2 replaces the expectation over \(\pi\) with a **max** — Bellman optimality.

Next → [Bellman optimality](./02_bellman_optimality.md)

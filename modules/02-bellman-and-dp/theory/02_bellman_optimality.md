# Lesson 2 — Bellman Optimality Equations

← [Bellman expectation](./01_bellman_expectation.md) · [Hub](../theory.md) · Next → [Policy evaluation](./03_policy_evaluation.md)

---

## Learning objectives

- State Bellman optimality equations for \(v_*\) and \(q_*\)
- Relate \(v_*\) to greedy policies over \(q_*\)
- Contrast \(T^\pi\) vs \(T^*\)
- Preview why DP control algorithms work

---

## Real-world analogy

Best possible career value in a situation = take the **best available action now**, then live optimally forever after.  
Not “average over your current habit \(\pi\)” — **max** over actions.

---

## Optimal values

\[
v_*(s)=\max_\pi v_\pi(s), \qquad
q_*(s,a)=\max_\pi q_\pi(s,a)
\]

There exists at least one deterministic optimal policy \(\pi_*\).

---

## Bellman optimality for \(v_*\)

\[
\boxed{
v_*(s)
=
\max_a
\left[
  r(s,a) + \gamma \sum_{s'} P(s'|s,a)\, v_*(s')
\right]
}
\]

For \(q_*\):

\[
\boxed{
q_*(s,a)
=
r(s,a) + \gamma \sum_{s'} P(s'|s,a)\, \max_{a'} q_*(s',a')
}
\]

Relations:

\[
v_*(s)=\max_a q_*(s,a)
\]

\[
\pi_*(s)\in\arg\max_a q_*(s,a)
\quad\text{(any greedy selection)}
\]

```text
Expectation backup (π fixed):   sum_a π(a|s) * […]
Optimality backup:              max_a […]
```

---

## Operator \(T^*\)

\[
(T^* v)(s)
=
\max_a
\left[
  r(s,a) + \gamma \sum_{s'} P(s'|s,a)\, v(s')
\right]
\]

\[
v_* = T^* v_*
\]

Also a \(\gamma\)-contraction for \(\gamma<1\). Value iteration: \(v_{k+1}=T^* v_k\) (Lesson 5).

```mermaid
flowchart LR
  v0[v0] -->|T*| v1[v1] -->|T*| v2[v2] -->|…| vs[v*]
```

---

## Why greedy w.r.t. \(q_*\) is optimal

If \(\pi_*(s)\in\arg\max_a q_*(s,a)\), then \(v_{\pi_*}=v_*\).  
Intuition: the optimality equation says the backup of the greedy choice matches \(v_*\); with contraction uniqueness, that policy’s value is \(v_*\).

**Caution:** greedy w.r.t. an **approximate** \(\hat q\) is not automatically optimal — policy improvement (Lesson 4) still helps monotonically when using true \(q_\pi\).

---

## Expectation vs optimality — side by side

| | Bellman expectation | Bellman optimality |
|--|---------------------|--------------------|
| Object | \(v_\pi\), \(q_\pi\) | \(v_*\), \(q_*\) |
| Action mix | \(\sum_a \pi(a|s)\) | \(\max_a\) |
| Operator | \(T^\pi\) | \(T^*\) |
| Algorithms | policy evaluation | VI; also used inside PI improvement |

TD / DQN later **sample-approximate** these backups without knowing \(P\).

---

## Where this shows up in code

```python
# Optimality backup (one sweep)
Q = R + gamma * (P * V[None, None, :]).sum(axis=-1)  # (n_s, n_a)
V = Q.max(axis=1)
pi_det = Q.argmax(axis=1)
```

DQN target (preview): \(y = r + \gamma \max_{a'} Q_{\theta^-}(s',a')\) — sample version of the \(q_*\) backup (with a target network).

---

## Failure modes / common bugs

1. **Using \(\sum_a\) when you meant \(\max_a\)** (evaluating vs controlling).
2. **Argmax ties** — any tie-breaking is fine for optimality; be consistent for tests.
3. **Applying \(\max\) inside the expectation over \(s'\) incorrectly** — \(\max\) is on actions, not states:

\[
\max_a \sum_{s'} P(\cdots) \neq \sum_{s'} P(\cdots)\max_a
\]
   (unless deterministic transitions). The correct \(v_*\) equation already places \(\max_a\) **outside** the sum over \(a\)’s backup; inside a fixed \(a\), sum over \(s'\) only.

4. **Terminals:** \(v_*(t)=0\), never \(\max\) a positive loop if you modeled terminals wrong.

---

## Check yourself

1. Write the Bellman optimality equation for \(v_*(s)\).
2. Write \(q_*(s,a)\) in terms of \(\max_{a'} q_*(s',a')\).
3. How do you read a deterministic \(\pi_*\) from \(q_*\)?
4. Name one algorithmic difference between applying \(T^\pi\) and \(T^*\).

<details>
<summary>Answers</summary>

1. \(v_*(s)=\max_a\big[r(s,a)+\gamma\sum_{s'}P(s'|s,a)v_*(s')\big]\).  
2. \(q_*(s,a)=r(s,a)+\gamma\sum_{s'}P(s'|s,a)\max_{a'}q_*(s',a')\).  
3. \(\pi_*(s)\in\arg\max_a q_*(s,a)\).  
4. \(T^\pi\) averages actions with \(\pi\); \(T^*\) takes \(\max_a\). PE iterates \(T^\pi\); VI iterates \(T^*\).

</details>

---

## What’s next

Lesson 3 turns \(T^\pi\) into the practical **iterative policy evaluation** algorithm.

Next → [Policy evaluation](./03_policy_evaluation.md)

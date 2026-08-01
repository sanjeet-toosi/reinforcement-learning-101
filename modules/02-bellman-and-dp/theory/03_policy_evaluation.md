# Lesson 3 — Policy Evaluation

← [Bellman optimality](./02_bellman_optimality.md) · [Hub](../theory.md) · Next → [Policy improvement & iteration](./04_policy_improvement_iteration.md)

---

## Learning objectives

- Implement iterative policy evaluation as repeated application of \(T^\pi\)
- Choose synchronous vs in-place updates knowingly
- Stop on a \(\|\Delta\|_\infty\) threshold
- Handle terminal states

---

## Intuition

Fixed policy \(\pi\) → the MDP becomes a Markov reward process.  
Policy evaluation = compute \(v_\pi\) (or \(q_\pi\)).

Exact linear solve: \(v=(I-\gamma P_\pi)^{-1}r_\pi\).  
**Iterative PE** is simpler and matches how we think about backups.

---

## Algorithm — iterative policy evaluation

```text
Input: π, P, R, γ, θ (threshold)
Initialize V(s) = 0 for all s  (V(terminal)=0 always)

repeat:
    Δ ← 0
    for each s in S:                      # synchronous: use a copy V_old
        v ← V(s)
        V(s) ← Σ_a π(a|s) [ R(s,a) + γ Σ_{s'} P(s'|s,a) V_old(s') ]
        Δ ← max(Δ, |v − V(s)|)
until Δ < θ
return V ≈ vπ
```

### Pseudocode (Python-shaped)

```python
def policy_evaluation(P, R, pi, gamma, theta=1e-6, max_iters=10_000):
    n_s, n_a, _ = P.shape
    V = np.zeros(n_s)
    for _ in range(max_iters):
        V_old = V.copy()
        Q = R + gamma * (P * V_old[None, None, :]).sum(axis=-1)
        V = (pi * Q).sum(axis=1)
        # force terminals if you track them explicitly
        if np.max(np.abs(V - V_old)) < theta:
            break
    return V
```

---

## Synchronous vs asynchronous

| Mode | Rule | Pros |
|------|------|------|
| Synchronous | backup all \(s\) from \(V_k\) → \(V_{k+1}\) | matches \(T^\pi\) proof cleanly |
| In-place (Gauss–Seidel) | overwrite \(V(s)\) immediately | often fewer sweeps in practice |

Both converge under standard discounted finite MDP assumptions; thresholds differ slightly in speed.

---

## Convergence

For \(\gamma<1\):

\[
\|V_{k+1}-v_\pi\|_\infty \le \gamma \|V_k-v_\pi\|_\infty
\]

Error shrinks geometrically. Rule of thumb: iterations needed scale like \(\log(\epsilon)/\log(\gamma)\) for tolerance \(\epsilon\).

For episodic \(\gamma=1\) with absorbing terminals, iteration still works if every trajectory ends (proper policies); be careful with loops under \(\gamma=1\).

---

## \(q_\pi\) evaluation

Same idea:

\[
Q(s,a) \leftarrow r(s,a)+\gamma\sum_{s'}P(s'|s,a)\sum_{a'}\pi(a'|s')Q(s',a')
\]

Or evaluate \(v_\pi\) then set \(Q(s,a)=r(s,a)+\gamma\sum_{s'}P(s'|s,a)V(s')\).

---

## Where this shows up in code

- This module’s lab: implement PE on Gridworld for a fixed \(\pi\)
- Monte Carlo / TD: **sample-based** policy evaluation without \(P\)
- Actor–critic: critic ≈ online PE of current \(\pi\)

---

## Worked numeric sweep

Two nonterminal states? Use the 2-state episodic toy from the lab:

- \(s_0 \xrightarrow{a} s_1\) with \(r=1\), \(s_1\) absorbing terminal with \(r=0\), \(\gamma=0.9\), \(\pi\) unique action.

Initialize \(V=[0,0]\). One \(T^\pi\) backup:

\[
V'(0)=1+\gamma V(1)=1, \qquad V'(1)=0
\]

Already at the fixed point. Longer Gridworld chains need many sweeps roughly on the order of the effective horizon.

### Connection to exact solve

\[
v_\pi=(I-\gamma P_\pi)^{-1}r_\pi
\]

Iterative PE is applied \(T^\pi\) until \(\|V_{k+1}-V_k\|_\infty<\theta\). For debugging tiny MDPs, compare against `np.linalg.solve`.

---

## Failure modes / common bugs

1. **In-place update while still reading \(V\) as if synchronous** — nondeterministic order bugs in tests.
2. **Not zeroing terminals** every sweep.
3. **Stopping on mean error** instead of \(\max\) — a few states stay wrong.
4. **\(\theta\) too loose** — improvement step sees a bad \(Q\).
5. **Policy rows not normalized** — silent wrong \(T^\pi\).
6. **Comparing PE of \(\pi\) to \(v_*\)** — different objects.
7. **Leaving NaNs in \(P\)** for unreachable \((s,a)\) — multiply carefully or mask.

---

## Shape checklist

| Array | Shape |
|-------|-------|
| `P` | `(n_s, n_a, n_s)` |
| `R` | `(n_s, n_a)` |
| `pi` | `(n_s, n_a)` |
| `V` | `(n_s,)` |
| `Q` | `(n_s, n_a)` |

---

## Check yourself

1. What operator is one PE sweep applying?
2. Write the update for \(V(s)\) under \(\pi\).
3. Name a reasonable stopping rule.
4. Why copy `V_old` in synchronous PE?

<details>
<summary>Answers</summary>

1. \(T^\pi\).  
2. \(V(s)\leftarrow\sum_a\pi(a|s)[R(s,a)+\gamma\sum_{s'}P(s'|s,a)V(s')]\).  
3. Stop when \(\max_s |V_{k+1}(s)-V_k(s)|<\theta\).  
4. So every state’s backup uses the same iterate \(V_k\), matching \(V_{k+1}=T^\pi V_k\).

</details>

---

## What’s next

Lesson 4 improves \(\pi\) using \(q_\pi\) and wraps evaluate→improve into **policy iteration**.

Next → [Policy improvement & iteration](./04_policy_improvement_iteration.md)

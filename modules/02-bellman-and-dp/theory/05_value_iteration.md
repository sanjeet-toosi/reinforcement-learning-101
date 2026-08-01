# Lesson 5 — Value Iteration

← [Policy improvement & iteration](./04_policy_improvement_iteration.md) · [Hub](../theory.md) · Next → Module 03

---

## Learning objectives

- Derive value iteration as iteration of \(T^*\)
- Implement VI and extract \(\pi_*\) by greedy readout
- Compare VI vs policy iteration (cost, simplicity)
- Know stopping criteria and common pitfalls

---

## Intuition

Instead of fully evaluating a policy, repeatedly apply the **optimality backup**:  
assume you will act optimally forever after, and update every state’s value accordingly.  
When the value function settles, read out a greedy policy.

---

## Algorithm

Recall

\[
(T^* V)(s)=\max_a\Big[r(s,a)+\gamma\sum_{s'}P(s'|s,a)V(s')\Big]
\]

**Value iteration:**

```text
Initialize V(s) = 0 (terminals stay 0)

repeat:
    Δ ← 0
    for each s:
        v ← V(s)
        V(s) ← max_a [ R(s,a) + γ Σ_{s'} P(s'|s,a) V_old(s') ]
        Δ ← max(Δ, |v − V(s)|)
until Δ < θ

π(s) ← argmax_a [ R(s,a) + γ Σ_{s'} P(s'|s,a) V(s') ]
return V ≈ v*, π ≈ π*
```

```python
def value_iteration(P, R, gamma, theta=1e-8, max_iters=10_000):
    n_s = P.shape[0]
    V = np.zeros(n_s)
    for _ in range(max_iters):
        V_old = V.copy()
        Q = R + gamma * (P * V_old[None, None, :]).sum(axis=-1)
        V = Q.max(axis=1)
        if np.max(np.abs(V - V_old)) < theta:
            break
    pi = Q.argmax(axis=1)
    return V, pi
```

---

## Why it works

\(T^*\) is a \(\gamma\)-contraction ⇒ unique fixed point \(v_*\).  
\(V_{k+1}=T^*V_k \to v_*\).  
Greedy policy w.r.t. exact \(v_*\) is optimal; for approximate \(V\), the policy is near-optimal with bounds involving \(\|V-v_*\|_\infty\) (see SB for theorems).

---

## VI vs PI

| | Policy iteration | Value iteration |
|--|------------------|-----------------|
| Inner loop | almost exact PE | one \(T^*\) sweep (typical) |
| Outer loop | improve \(\pi\) | implicit in \(\max\) |
| Finite termination | yes (exact PE) | asymptotically / threshold |
| Practical | fewer outer iters, heavier inner | simple, often faster wall-clock |

Truncated PI interpolates between them.

```mermaid
flowchart TB
  subgraph PI
    e[Evaluate π] --> i[Improve π]
    i --> e
  end
  subgraph VI
    t["V ← T* V"] --> t
  end
```

---

## Stopping: values vs policy

Stopping on \(\|V_{k+1}-V_k\|_\infty<\theta\) is standard.  
Sometimes the **greedy policy stabilizes** before values fully settle — you can also stop when \(\arg\max\) actions stop changing for several sweeps (heuristic).

---

## Where this shows up in code

- Homework `value_iteration.py`
- Mini-project: heatmap of \(V\) on Gridworld
- Conceptual ancestor of **Q-learning / DQN** backups (sample \(T^*\) on \(q\))

---

## Failure modes / common bugs

1. **Extracting \(\pi\) from intermediate \(V\)** before convergence — suboptimal.
2. **In-place VI** with arbitrary state order — usually OK but tests may expect synchronous.
3. **θ too large** — “converged” policy still wrong on long-horizon grids.
4. **γ=1 with loopy non-terminal rewards** — values diverge.
5. **Integer rewards / float32** accumulation mismatch vs reference `float64`.
6. **Not freezing terminals** at 0 after each sweep.

---

## Complexity

Each sweep: \(O(|\mathcal{S}|^2|\mathcal{A}|)\) with dense \(P\), or better if \(P(\cdot|s,a)\) is sparse (Gridworld: few next states).

---

## Check yourself

1. Write the VI update for \(V(s)\).
2. How do you get \(\pi\) after VI?
3. Why does VI converge for \(\gamma<1\)?
4. Give one reason you might prefer PI over VI.

<details>
<summary>Answers</summary>

1. \(V(s)\leftarrow\max_a[R(s,a)+\gamma\sum_{s'}P(s'|s,a)V(s')]\).  
2. \(\pi(s)\in\arg\max_a[R(s,a)+\gamma\sum_{s'}P(s'|s,a)V(s')]\).  
3. \(T^*\) is a \(\gamma\)-contraction ⇒ iteration → unique fixed point \(v_*\).  
4. Exact PE + improvement can terminate in finite steps with an exact optimal deterministic policy; sometimes fewer expensive iterations on tiny MDPs.

</details>

---

## What’s next

When \(P\) is **unknown**, we cannot run DP directly. Module 03 estimates values from **sampled complete returns** — Monte Carlo methods.

→ [`modules/03-monte-carlo/`](../../03-monte-carlo/)

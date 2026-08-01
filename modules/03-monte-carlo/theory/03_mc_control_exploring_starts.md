# Lesson 3 — MC Control & Exploring Starts

← [First vs every visit](./02_first_vs_every_visit.md) · [Hub](../theory.md) · Next → [Epsilon-soft policies](./04_epsilon_soft_policies.md)

---

## Learning objectives

- Cast MC control as GPI with MC-estimated \(q\)
- Explain the exploration problem for deterministic greedy policies
- Implement Monte Carlo ES (exploring starts)
- Know why ES is awkward in many Gymnasium envs

---

## Intuition

Control = find \(\pi_*\).  
GPI recipe: estimate \(q_\pi\) (MC), then greedify.  
Problem: a greedy deterministic \(\pi\) may **never visit** many \((s,a)\), so their \(Q\) estimates never improve — you can get stuck with a suboptimal policy that never tries the optimal action.

**Exploring starts (ES):** force every episode to begin with a **random** \((s_0,a_0)\) covering all pairs infinitely often (in theory).

---

## On-policy MC control with ES

Target: improve toward optimal among policies that… actually, ES aims at \(\pi_*\) for the MDP.

```text
Initialize Q(s,a) arbitrarily, π greedy w.r.t. Q
Returns(s,a) ← empty lists  (or use incremental counts)

loop forever:
    Choose S0,A0 randomly such that all pairs possible   # exploring start
    Generate episode from (S0,A0) following π thereafter
    G ← 0
    for t = T-1 … 0:
        G ← R_{t+1} + γ G
        if (S_t,A_t) is first visit in this episode:
            update Q(S_t,A_t) toward G
            π(S_t) ← argmax_a Q(S_t,a)
```

This is **GLIE-style** hope: with ES, all pairs keep being tried as starts.

```mermaid
flowchart LR
  ES[Exploring start S0,A0] --> ep[Roll out π]
  ep --> mc[MC update Q]
  mc --> greedy[π ← greedy Q]
  greedy --> ES
```

---

## Math sketch

For fixed \(\pi\), FV-MC \(Q\to q_\pi\).  
Greedy improvement gives \(\pi'\) with \(v_{\pi'}\ge v_\pi\).  
With continued exploration of all actions (via ES), the limit point satisfies Bellman optimality — \(\pi_*\).

(Rigorous GLIE theorems have technical conditions; for this course, own the algorithm + intuition.)

---

## Pseudocode — incremental FV MC ES

```python
Q = np.zeros((n_s, n_a))
N = np.zeros((n_s, n_a))
pi = np.zeros(n_s, dtype=int)  # deterministic

for ep in range(num_episodes):
    s0 = rng.integers(n_s)          # skip terminals in practice
    a0 = rng.integers(n_a)
    states, actions, rewards = generate_from(s0, a0, pi)
    returns = discount_cumsum(rewards, gamma)
    seen = set()
    for t in range(len(actions)):
        sa = (states[t], actions[t])
        if sa in seen:
            continue
        seen.add(sa)
        G = returns[t]
        N[sa] += 1
        Q[sa] += (G - Q[sa]) / N[sa]
        pi[states[t]] = np.argmax(Q[states[t]])
```

Note: improvement can run **inside** the episode loop (after each FV update) or once per episode — both appear in literature; per-update greedify is common in SB pseudocode.

---

## Why ES is hard in Gymnasium

`env.reset()` typically samples from a **fixed start distribution**, not arbitrary \((s,a)\).  
You often **cannot** teleport to every state or force an arbitrary first action as a true environment start.

Workarounds:

1. Custom env / wrapper that allows settable state (Gridworld tabular)
2. Abandon ES → **ε-soft** on-policy control (Lesson 4)
3. Off-policy MC with a behavior policy that explores (Lesson 5)

---

## Where this shows up in code

Homework: implement ES on **tabular Gridworld** where you control `P` and can sample any `s0`.  
Blackjack (SB) uses a natural exploratory start distribution over dealer/player sums — closer to ES.

---

## Shape / code mapping

| Object | Shape / type | Role |
|--------|--------------|------|
| `Q` | `(n_s, n_a)` float | estimated \(q_\pi\) / toward \(q_*\) |
| `N` | `(n_s, n_a)` int | visit counts for incremental mean |
| `pi` | `(n_s,)` int | deterministic greedy policy |
| `states`, `actions` | `(T,)` | episode trajectory |
| `returns` | `(T,)` | \(G_t\) aligned with decision times |
| `seen` | `set[(s,a)]` | first-visit bookkeeping **per episode** |

### Generating from an exploring start

```text
sample s0 uniform among non-terminals
sample a0 uniform in A
apply (s0,a0) → get R1, S1 from P,R
then for t=1… : a_t = π(s_t), step until terminal
```

If your lab only exposes `P,R` tensors (no Gymnasium), ES is natural: you pick any row of \(P\).

---

## Comparison table — ES vs ε-soft (preview)

| | Exploring starts | ε-soft (next lesson) |
|--|------------------|----------------------|
| Exploration | random \((S_0,A_0)\) | \(\pi(a\|s)\ge\varepsilon/\|A\|\) always |
| Needs settable state? | yes (usually) | no |
| Target | \(\pi_*\) (with caveats) | best ε-soft policy |
| Gymnasium-friendly? | rarely | yes |

---

## Failure modes / common bugs

1. **Greedy \(\pi\) with no ES / no ε** — silent suboptimal absorption.
2. **FV set on states not state-actions** for control.
3. **Improving \(\pi\) before updating \(Q\)** with the episode’s data inconsistently.
4. **Including impossible actions** in argmax (masking needed in some games).
5. **Tiny \(N(s,a)\)** → greedy flips wildly early; use optimistic init or more episodes.
6. **Sampling terminal \(s_0\)** as an exploring start — wasted episode / undefined actions.
7. **Forgetting to follow \(\pi\) after the forced \(A_0\)** — then you are not evaluating/improving a well-defined policy.

---

## Check yourself

1. Why can greedy MC control fail without exploration?
2. What does an exploring start choose randomly?
3. What is updated by MC in control: \(V\) or \(Q\)? Why?
4. Why is ES awkward with stock `gym.make` envs?

<details>
<summary>Answers</summary>

1. Many \((s,a)\) never appear, so bad \(Q\) entries never get corrected.  
2. The initial state-action pair \((S_0,A_0)\).  
3. \(Q\) — improvement needs action values.  
4. Reset distributions rarely let you start from every \((s,a)\).

</details>

---

## What’s next

Lesson 4 replaces ES with **ε-soft policies** — the practical on-policy approach.

Next → [Epsilon-soft policies](./04_epsilon_soft_policies.md)

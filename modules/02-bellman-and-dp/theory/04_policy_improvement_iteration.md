# Lesson 4 — Policy Improvement & Policy Iteration

← [Policy evaluation](./03_policy_evaluation.md) · [Hub](../theory.md) · Next → [Value iteration](./05_value_iteration.md)

---

## Learning objectives

- State the policy improvement theorem
- Build a greedy policy from \(q_\pi\)
- Assemble **policy iteration** (evaluate ↔ improve)
- Understand generalized policy iteration (GPI) as the master diagram

---

## Intuition

If you know how good each action is **under your current habits** (\(q_\pi\)), then **always picking the best action** cannot hurt — and often helps.  
Repeat: evaluate the new habits, improve again, until stable.

---

## Policy improvement theorem (statement)

Given \(\pi\), define a new policy \(\pi'\) that is greedy w.r.t. \(q_\pi\):

\[
\pi'(s) \in \arg\max_a q_\pi(s,a)
\]

(or more generally \(\pi'\) satisfies \(q_\pi(s,\pi'(s)) \ge v_\pi(s)\) for all \(s\)).

Then

\[
v_{\pi'}(s) \ge v_\pi(s) \quad \forall s
\]

If equality holds for all \(s\), then both are optimal (\(v_\pi=v_*\)).

**Proof idea (sketch):** one-step improvement inequality extends by rolling out \(\pi'\) forever (monotonicity of backups). Full proof in Sutton & Barto §4.2 — you should be able to outline it.

---

## Computing \(q_\pi\) from \(v_\pi\)

After PE gives \(V\approx v_\pi\):

\[
Q(s,a)= r(s,a)+\gamma\sum_{s'}P(s'|s,a)\,V(s')
\]

```python
Q = R + gamma * (P * V[None, None, :]).sum(axis=-1)
pi_new_det = Q.argmax(axis=1)
# stochastic form: one-hot rows
```

---

## Algorithm — policy iteration

```text
Input: P, R, γ
Initialize π (e.g. uniform or random deterministic)

loop:
    V ← PolicyEvaluation(π, P, R, γ)     # until near-fixed-point
    π' ← Greedy(V) or Greedy(Q from V)
    if π' == π:
        return π, V                      # optimal
    π ← π'
```

Finite MDPs: only finitely many deterministic policies → PI terminates with \(\pi_*\) (when evaluation is exact).

```mermaid
flowchart LR
  pi[π] --> pe[Evaluate vπ]
  pe --> q[Compute qπ]
  q --> greedy[Greedy π']
  greedy -->|π'≠π| pi
  greedy -->|π'=π| done[π* / v*]
```

---

## Generalized policy iteration (GPI)

Any interplay of:

1. **Policy evaluation** — make value consistent with \(\pi\)
2. **Policy improvement** — make \(\pi\) greedy w.r.t. values

```text
   policy π  ---- improve ---->  policy π
       |                            ^
    evaluate                     evaluate
       v                            |
   value v  ---- improve -------/ (make π greedy w.r.t. v)
```


Value iteration, SARSA, Q-learning, actor–critic — all are GPI cousins with different ways to approximate the two arrows.

---

## Truncated policy iteration

Exact PE each outer loop can be expensive. Alternatives:

- Stop PE early after \(k\) sweeps (**modified / truncated PI**)
- \(k=1\) related closely to value iteration

Tradeoff: more outer loops vs cheaper inner evaluation.

---

## Where this shows up in code

Homework `policy_iteration.py` in this module.  
Later: **soft** improvement via ε-greedy (MC / TD control) preserves exploration while obeying GPI spirit.

---

## Failure modes / common bugs

1. **Improving with \(Q\) from a stale / half-evaluated \(V\)** — may lose monotonicity in practice if PE is too rough (still often works; know the risk).
2. **Floating policies never “equal”** — compare argmax actions, not float arrays of \(\pi\).
3. **Greedy without breaking ties stably** — flapping between equally good actions; equality check fails.
4. **Forgetting terminals in \(Q\)** — inventing fake profitable actions from `DONE`.
5. **Off-by-one γ** in \(Q\) formula.

---

## Worked micro-PI

Two actions, one state, terminate after one step: \(q(s,a_1)=1\), \(q(s,a_2)=2\).  
Start from \(\pi=a_1\): \(v=1\). Improve → \(a_2\), \(v=2\). Next improve: stay. Done.

---

## Check yourself

1. State the conclusion of the policy improvement theorem.
2. How do you form \(\pi'\) from \(q_\pi\)?
3. When does PI stop?
4. What is GPI in one sentence?

<details>
<summary>Answers</summary>

1. Greedy \(\pi'\) w.r.t. \(q_\pi\) satisfies \(v_{\pi'}\ge v_\pi\); equality everywhere ⇒ optimal.  
2. \(\pi'(s)\in\arg\max_a q_\pi(s,a)\).  
3. When the greedy policy equals the current policy (stable) — then \(v=v_*\).  
4. Any scheme that alternates (possibly approximate) evaluation and improvement toward \(\pi_*/v_*\).

</details>

---

## What’s next

Lesson 5 presents **value iteration** — iterate \(T^*\) without fully separating evaluation and improvement.

Next → [Value iteration](./05_value_iteration.md)

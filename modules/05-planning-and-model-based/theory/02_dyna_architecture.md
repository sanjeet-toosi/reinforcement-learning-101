# Lesson 2 — Dyna Architecture

← [Model-based intuition](./01_model_based_intuition.md) · [Hub](../theory.md) · Next → [When models help](./03_when_models_help.md)

---

## Learning objectives

- Draw the Dyna loop: real update, model update, \(n\) planning updates
- Write tabular Dyna-Q pseudocode
- Explain what is sampled during planning
- Set \(n=0\) and recover Q-learning

---

## Real-world example

A firefighter drills (plans) in a simulator between real calls. Each real call updates both their instincts (direct RL) and the drill scenarios they rehearse (model). More drills per call → faster skill growth — until the simulator mismatches reality.

---

## Dyna-Q in one picture

```mermaid
flowchart TB
  A["Observe S"] --> B["A ← ε-greedy(Q,S)"]
  B --> C["Take action in REAL env → R, S'"]
  C --> D["Q-learning update on (S,A,R,S')"]
  C --> E["Model(S,A) ← (R,S')"]
  E --> F["Repeat n times:"]
  F --> G["Sample (s,a) previously observed"]
  G --> H["(r,s') ← Model(s,a)"]
  H --> I["Q-learning update on (s,a,r,s')"]
  I --> F
  D --> J["S ← S'"]
  I --> J
```

---

## Updates (same Q-learning backup both times)

**Direct & planning backup:**

\[
Q(s,a) \leftarrow Q(s,a) + \alpha \big[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \big]
\]

Only the **source** of \((s,a,r,s')\) changes: real env vs model.

---

## Algorithm — Tabular Dyna-Q

```text
Initialize Q(s,a), Model(s,a)
n ← number of planning steps

for each episode / continuing:
    S ← initial state  (or current state)
    loop:
        A ← ε-greedy(Q, S)
        R, S' ← REAL env.step(A)
        Q(S,A) ← Q(S,A) + α [ R + γ max_a Q(S',a) − Q(S,A) ]
        Model(S,A) ← (R, S')              # deterministic tabular
        repeat n times:
            s, a ← random previously observed state-action pair
            r, s' ← Model(s, a)
            Q(s,a) ← Q(s,a) + α [ r + γ max_a' Q(s',a') − Q(s,a) ]
        S ← S'
```

Special case: \(n=0\) → **exactly Q-learning**.

---

## What to store for sampling

Maintain a set / list of pairs you have actually seen:

```text
seen = { (s,a) that occurred in the real env }
```

Planning samples uniformly from `seen` (common educational choice). More advanced: prioritized sweeping (optional).

ASCII memory:

```text
Real experience buffer (implicit in Model keys):
  (0, RIGHT) → (r=-1, s'=1)
  (1, UP)    → (r=-1, s'=5)
  ...

Planning step:
  pick (1, UP) → pretend that transition → Q update
```

---

## Deterministic vs stochastic models

| Env | Tabular model practice |
|-----|------------------------|
| Deterministic gridworld | Last \((r,s')\) is exact |
| Stochastic | Store counts; sample from empirical \(\hat{p}\); last-sample model is biased |

This course’s lab assumes a **small deterministic** (or nearly) discrete env.

---

## Where this shows up in code

[`labs/lab_01_dyna_q.py`](../labs/lab_01_dyna_q.py):

```python
# after real step
Q[s, a] += alpha * (r + gamma * Q[s_next].max() * (not terminated) - Q[s, a])
model[(s, a)] = (r, s_next, terminated)
seen.append((s, a))

for _ in range(n_planning):
    ss, aa = seen[rng.integers(len(seen))]
    rr, ssp, term = model[(ss, aa)]
    Q[ss, aa] += alpha * (rr + gamma * Q[ssp].max() * (not term) - Q[ss, aa])
```

---

## Failure modes

| Bug | Symptom |
|-----|---------|
| Plan before any real data | Empty `seen` |
| Sample random \((s,a)\) never visited | Hallucinated transitions |
| Forget direct real update | Only planning on stale model |
| Treat truncation as model terminal forever | Undervalue time-limited tasks |
| \(n\) enormous on wrong model | Fast divergence from truth |

---

## Check yourself

1. List the three things Dyna-Q does after a real transition.
2. What does \(n=0\) reduce to?
3. During planning, where do \((r,s')\) come from?
4. Why sample only previously observed \((s,a)\)?

<details>
<summary>Answers</summary>

1. Q-learning update on real data; update model; \(n\) simulated Q-learning updates.  
2. Ordinary Q-learning.  
3. From the model, not the real env.  
4. The model only has reliable entries for pairs it has seen (tabular Dyna).

</details>

---

## What’s next

When planning helps — and when it is a trap.

Next → [When models help](./03_when_models_help.md)

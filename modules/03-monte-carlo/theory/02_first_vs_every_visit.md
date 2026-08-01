# Lesson 2 — First-Visit vs Every-Visit MC

← [MC prediction](./01_mc_prediction.md) · [Hub](../theory.md) · Next → [MC control & ES](./03_mc_control_exploring_starts.md)

---

## Learning objectives

- Define first-visit and every-visit MC
- Implement the “seen this episode” mask correctly
- Know which variant textbooks emphasize and why both converge

---

## Definitions

Consider one episode and a state \(s\) that appears at times \(t_1 < t_2 < \ldots\)

### First-visit (FV)

Only the **first** time \(s\) appears in the episode contributes a return sample:

\[
\text{use } G_{t_1} \text{ only}
\]

### Every-visit (EV)

**Every** occurrence contributes:

\[
\text{use } G_{t_1}, G_{t_2}, \ldots
\]

```text
Episode states:  A  B  A  C  A  T
Returns G_t:     … for each time index

FV for A: update only at the first A
EV for A: update at all three A visits
```

---

## Why both are valid

For finite MDPs / episodic tasks, **both** FV and EV MC converge to \(v_\pi\) as episodes → ∞ under standard assumptions (Sutton & Barto).

Differences:

| | First-visit | Every-visit |
|--|-------------|-------------|
| Samples per episode | ≤ 1 per state | = # visits |
| Independence of samples | cleaner classic analysis | returns overlapping / dependent |
| Variance / speed | often similar in practice | more updates, correlated |
| Code complexity | need a `visited` set | simpler loop |

Interview default: **first-visit MC** for prediction, unless asked otherwise.

---

## Algorithm — first-visit MC prediction

```text
Initialize V(s), N(s) ← 0

for each episode:
    Generate episode under π
    G ← 0
    visited ← empty set
    for t = T-1 … 0:
        G ← R_{t+1} + γ G
        s ← S_t
        if s not in visited:          # first visit looking backward?
```

**Careful:** “first visit” is first in **time order**, not first when scanning backward.

Correct pattern:

```text
Compute all G_t first (or scan backward carefully)
Let first_time[s] = min { t : S_t = s }
for each s that appeared:
    update V(s) using G_{first_time[s]}
```

Backward scan trick used in many codes:

```text
G ← 0
seen ← empty
for t = T-1 … 0:
    G ← R_{t+1} + γ G
    s ← S_t
    if s ∉ seen:
        seen.add(s)
        N[s]+=1; V[s]+= (G-V[s])/N[s]
```

When scanning **backward**, the first time you encounter \(s\) is its **last** visit in the episode — that would be **last-visit**, not first-visit!

**Common bug:** backward `seen` set implements last-visit unless you mark visits on a forward pass.

### Safe FV implementation

```python
# forward: record first occurrence index
first = {}
for t, s in enumerate(states):  # states length T (nonterminal…)
    if s not in first:
        first[s] = t

# compute returns[t] for all t (backward cumsum)
returns = discount_cumsum(rewards, gamma)

for s, t in first.items():
    N[s] += 1
    V[s] += (returns[t] - V[s]) / N[s]
```

---

## Every-visit incremental (simple)

```python
returns = discount_cumsum(rewards, gamma)
for t, s in enumerate(states):
    N[s] += 1
    V[s] += (returns[t] - V[s]) / N[s]
```

---

## Where this shows up in code

Lab asks for **first-visit** — graders / DP comparisons often assume FV.  
Blackjack in SB is traditionally FV-MC control.

---

## Failure modes / common bugs

1. **Backward `seen` ⇒ last-visit** while commenting “first-visit.”
2. **Including terminal state** as a visit with nonzero \(G\).
3. **Reusing `seen` across episodes** without clearing.
4. **Updating \(Q(s,a)\) with FV on \(s\) only** — for control, FV is on **state-action pairs** \((s,a)\).

---

## Check yourself

1. In FV-MC, how many updates can state \(s\) get from one episode?
2. Why is a backward `seen` set not FV?
3. Do FV and EV converge to different targets (in the limit)?
4. For \(q_\pi\), what is a “visit”?

<details>
<summary>Answers</summary>

1. At most one.  
2. The first encounter when scanning backward is the last visit chronologically.  
3. No — both → \(v_\pi\) (under standard conditions).  
4. A time \(t\) with \(S_t=s\) and \(A_t=a\).

</details>

---

## What’s next

Lesson 3 moves from prediction to **control** with exploring starts.

Next → [MC control & exploring starts](./03_mc_control_exploring_starts.md)

# Lesson 4 — The Deadly Triad

← [Features & tile coding](./03_features_and_tile_coding.md) · [Hub](../theory.md) · Next → [Experience replay motivation](./05_experience_replay_motivation.md)

---

## Learning objectives

- Name the three ingredients of the **deadly triad**
- Explain why tabular Q-learning can be fine while FA Q-learning diverges
- Connect the triad to DQN’s stabilizing tricks (preview)
- Recognize divergence symptoms in training curves

---

## Real-world example

Three mild drugs, each safe alone, lethal together.  
Similarly: function approximation, bootstrapping, and off-policy learning are each useful — **combined**, they can make value learning diverge.

---

## The triad

```text
        Function approximation
                 ╱    ╲
                ╱      ╲
     Bootstrapping ---- Off-policy training
```

| Ingredient | Meaning | Example |
|------------|---------|---------|
| **Function approximation** | Shared parameters across states | Linear FA, neural nets |
| **Bootstrapping** | Targets use current value estimates | TD, Q-learning |
| **Off-policy** | Update distribution ≠ target policy | Q-learning with ε-greedy / replay |

```mermaid
flowchart TB
  FA["Function approximation"]
  BS["Bootstrapping (TD targets)"]
  OP["Off-policy data"]
  FA --> D["Risk of instability / divergence"]
  BS --> D
  OP --> D
```

---

## Why it bites

In tabular TD, each state’s estimate is independent — errors stay local; classical algorithms converge under conditions.

With FA, updating \(w\) to fix one state **moves** predictions elsewhere. Off-policy sampling can overweight weird states. Bootstrapping feeds those wrong values back into targets → feedback loop → \(\|w\|\to\infty\).

On-policy linear TD prediction is comparatively safe.  
Off-policy Q-learning + rich FA is not automatically safe.

---

## Symptoms

| Symptom | Possible triad-related cause |
|---------|------------------------------|
| \(Q\) magnitudes explode | Unstable bootstrap feedback |
| Loss ↑ while return ↓ | Targets chasing a moving bad net |
| Works tabular, breaks with net | FA + same off-policy TD rule |
| Sensitive to \(\alpha,\gamma\) | Narrow stability region |

---

## Mitigations (roadmap to Module 07)

| Trick | Which pressure it relieves |
|-------|----------------------------|
| Target network | Slows bootstrap target churn |
| Experience replay | Smooths / decorrelates updates (does **not** remove off-policy) |
| Double Q-learning | Reduces max overestimation |
| On-policy methods (SARSA, PG) | Avoid off-policy leg |
| Smaller \(\alpha\), reward scaling | Practical damping |

Replay + target net do **not** “prove” stability — they make deep Q-learning **often work**.

---

## Where this shows up in code

- Linear off-policy FA: [`lab_01_linear_fa.py`](../labs/lab_01_linear_fa.py) — watch for blow-ups if features/α are wild  
- DQN stabilizers: Module 07 theory lessons 02–03  

```python
# Dangerous pattern without stabilizers:
# u = r + gamma * max_a Q_theta(s_next, a)   # bootstrap through same θ, online stream
# loss = (u - Q_theta(s,a))**2
# u.backward()  # if u not detached — even worse
```

---

## Failure modes

| Bug / belief | Reality |
|--------------|---------|
| “Neural nets always diverge” | Often OK with replay + target + tuning |
| “Replay makes it on-policy” | No — still off-policy data |
| “Tabular Q-learning has the triad” | No FA → triad incomplete |
| Ignore reward scale | FA more fragile than tabular |

---

## Check yourself

1. List the three deadly triad ingredients.
2. Why is tabular Q-learning not an instance of the full triad?
3. Name two practical mitigations used in DQN.
4. Does experience replay make learning on-policy?

<details>
<summary>Answers</summary>

1. Function approximation, bootstrapping, off-policy learning.  
2. It has bootstrap + off-policy but **not** function approximation.  
3. Target network; experience replay (also reward scaling, Double DQN, etc.).  
4. No — it reuses past behavior data; still off-policy relative to the current target.

</details>

---

## What’s next

Why we store transitions and sample randomly — replay motivation.

Next → [Experience replay motivation](./05_experience_replay_motivation.md)

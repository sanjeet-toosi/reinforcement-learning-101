# Lesson 1 — Model-Based Intuition

← [Theory hub](../theory.md) · Next → [Dyna architecture](./02_dyna_architecture.md)

---

## Learning objectives

- Define an **environment model** \(\widehat{p}(s',r\mid s,a)\) (or simpler tabular memory)
- Contrast model-free learning with planning
- Give everyday analogies for “imagined rollouts”
- State what tabular Dyna stores in practice

---

## Real-world examples

### 1. Chess without moving pieces

You imagine “If I play Nf3, they play …, then I …” — that is **planning with a mental model** of the rules. The board (real env) is only used for the move you actually play.

### 2. GPS route preview

Maps app has a model of roads and traffic. It simulates routes before you drive. Bad traffic model → confidently wrong ETA.

### 3. Kitchen timing

You “know” boiling water takes ~5 minutes (model). You plan pasta start time without re-timing every day (planning). If altitude changes boil time, a stale model hurts.

---

## Mental model

```text
Model-free agent:
  "I tried (s,a), got r,s' — nudge Q(s,a)."

Model-based agent:
  "I tried (s,a), got r,s' — remember that.
   Also: replay memories / simulate → nudge Q many times."
```

| Piece | Role |
|-------|------|
| Policy / \(Q\) | What to do |
| Model | What the world does when you act |
| Planning | Use the model to improve \(Q\) / \(\pi\) without new env steps |

```mermaid
flowchart LR
  subgraph mf["Model-free"]
    E1[env] --> U1[update Q]
  end
  subgraph mb["Model-based"]
    E2[env] --> M[update model]
    M --> P[plan / simulate]
    P --> U2[update Q]
    E2 --> U2
  end
```

---

## What counts as a “model”?

In the MDP sense, a model predicts next-state / reward distributions:

\[
\widehat{p}(s', r \mid s, a) \approx p(s', r \mid s, a)
\]

**Tabular Dyna (this module):** for deterministic (or last-seen) dynamics, store a dict:

\[
\mathrm{Model}(s,a) = (r, s')
\]

No neural net required. Stochastic envs need counts / distributions — still a model.

**Not required to be deep:** a lookup table is a perfectly valid model.

---

## Planning vs learning (Sutton & Barto language)

- **Learning:** improve value/policy from **real** experience  
- **Planning:** improve value/policy from **simulated** experience drawn from a model  

Dyna mixes both every real step.

---

## Sample efficiency intuition

```text
Env steps are expensive (robot wear, game frames, $$ API).
CPU backups are cheap.

If the model is good enough:
  1 real transition → 1 real backup + n simulated backups
  → Q improves with fewer env interactions
```

If the model is **wrong**, planning rehearses lies — can hurt.

---

## Where this shows up in code

| Concept | Here / later |
|---------|----------------|
| Tabular `Model[(s,a)] = (r,s')` | [`lab_01_dyna_q.py`](../labs/lab_01_dyna_q.py) |
| Learned world models (deep) | Beyond core path (Dreamer-style); same *idea* |
| Search with known model | MCTS / AlphaZero family (optional reading) |

```python
model = {}  # (s, a) -> (r, s_next)
# after real transition:
model[(s, a)] = (r, s_next)
```

---

## Failure modes (preview)

| Issue | Effect |
|-------|--------|
| Model never updated | Planning from empty / stale memory |
| Plan only on unseen pairs | KeyError / useless samples |
| Stochastic env, store last sample only | Biased planning |
| Huge \(n\), bad model | Confidently wrong \(Q\) |

---

## Check yourself

1. In one sentence, what does an environment model predict?
2. How does planning differ from model-free learning?
3. Must a model be a neural network?
4. Why can planning improve sample efficiency?

<details>
<summary>Answers</summary>

1. Next reward / next state (distribution) given \((s,a)\).  
2. Planning updates values/policies using simulated experience from a model; model-free uses only real env transitions.  
3. No — a tabular map \((s,a)\mapsto(r,s')\) is a model.  
4. Each real transition can fuel many simulated backups, so \(Q\) improves with fewer env interactions (if the model is decent).

</details>

---

## What’s next

Lesson 2 pins down the full Dyna-Q algorithm — the one you will implement.

Next → [Dyna architecture](./02_dyna_architecture.md)

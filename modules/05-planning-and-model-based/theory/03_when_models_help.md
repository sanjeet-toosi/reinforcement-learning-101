# Lesson 3 — When Models Help

← [Dyna architecture](./02_dyna_architecture.md) · [Hub](../theory.md)

---

## Learning objectives

- Separate **sample efficiency** from **compute / wall-clock**
- Predict when Dyna beats Q-learning on env steps
- List failure modes: model error, non-stationarity, stochasticity
- Know what Dyna does *not* solve (exploration, function approx instability)

---

## Real-world example

Airline crew uses a flight simulator (model). Helps when aerodynamics match reality. Hurts when the sim omits icing — pilots “plan” confidently on fiction. Same for RL world models.

---

## When planning helps

| Condition | Why Dyna helps |
|-----------|----------------|
| Env steps expensive | Many backups per real step |
| Dynamics simple / deterministic | Tabular model accurate quickly |
| Sparse real experience | Replay consolidates rare transitions |
| Goal / reward changes, dynamics same | Replan with old model (advanced Dyna variants) |

Typical plot (real env steps on x-axis):

```text
Return
  ^
  |                 ____ Dyna n=50
  |            ____/
  |       ____/  Q-learning (n=0)
  |  ____/
  +------------------------→ real steps
```

Dyna often reaches good policies in **fewer env interactions**.

---

## When planning hurts or disappoints

| Condition | What goes wrong |
|-----------|-----------------|
| Model wrong / incomplete | Plans reinforce errors |
| Dynamics non-stationary | Stale `Model(s,a)` |
| Highly stochastic, last-sample model | Biased targets |
| Wall-clock limited, \(n\) huge | CPU thrash; slower than \(n=0\) |
| Need exploration of new states | Planning only rehearse **seen** pairs |

```mermaid
flowchart LR
  good["Good model"] --> help["Fewer env steps to good Q"]
  bad["Bad model"] --> hurt["Confidently wrong Q"]
  bigN["Large n + bad model"] --> hurt
```

---

## Sample efficiency ≠ wall-clock

| Metric | Q-learning | Dyna (\(n\gg 0\)) |
|--------|------------|-------------------|
| Env steps to solve | More | Often fewer |
| Compute per env step | Low | Higher (\(\propto n\)) |
| Wall-clock | Sometimes better | Sometimes worse |

Your homework must discuss **both**.

---

## What Dyna does not magically fix

- **Exploration:** still need ε-greedy (or better) in the real env  
- **Partial observability:** model of \(s\) may be insufficient  
- **Deadly triad / FA instability:** Module 06 — planning with approximators is delicate  
- **Deep world models:** distribution shift in imagined rollouts (open research)

---

## Practical checklist

```text
[ ] Start with n=0 baseline (Q-learning)
[ ] Add small n (5–50); compare learning curves vs *env steps*
[ ] Also plot vs wall-clock if claiming "faster"
[ ] Verify model entries match env on held-out (s,a)
[ ] If env stochastic, do not pretend last sample is truth
```

---

## Where this shows up in code

| Task | Artifact |
|------|----------|
| Implement Dyna | [`labs/lab_01_dyna_q.py`](../labs/lab_01_dyna_q.py) |
| Written comparison | [`homework/compare_q_vs_dyna.md`](../homework/compare_q_vs_dyna.md) |

Ablation: same seed, same ε schedule, vary only `n_planning`.

---

## Failure modes

| Bug / mistake | Symptom |
|---------------|---------|
| Compare algorithms on wall-clock only | Miss Dyna’s sample-efficiency win |
| Compare on env steps only with huge \(n\) | Ignore compute cost |
| Claim model-free “has no model” while using replay | Replay is a limited form of experience model |
| Never reset model when env changes | Silent policy rot |

---

## Check yourself

1. Name two conditions where Dyna should beat Q-learning on env steps.
2. Why might Dyna lose on wall-clock?
3. Why is planning on never-seen \((s,a)\) a bad idea in tabular Dyna?
4. Does Dyna remove the need for exploration in the real environment?

<details>
<summary>Answers</summary>

1. Expensive env steps + accurate/simple model (e.g. deterministic gridworld).  
2. Each real step runs \(n\) extra backups — CPU can dominate.  
3. No reliable model entry; you would invent transitions.  
4. No — you still must visit states/actions in the real env to fill the model and explore.

</details>

---

## Module wrap

Model-free TD (Module 04) + a tabular model + planning = Dyna-Q. Next, values will not fit in tables — [Module 06 Function Approximation](../../06-function-approximation/theory.md).

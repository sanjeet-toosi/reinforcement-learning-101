# Lesson 5 — Experience Replay Motivation

← [Deadly triad](./04_deadly_triad.md) · [Hub](../theory.md)

---

## Learning objectives

- Explain why online RL streams are **correlated** and non-i.i.d.
- Motivate a replay buffer as reuse + decorrelation
- Contrast replay with Dyna’s model (related but not identical)
- Preview the DQN replay API you will implement next module

---

## Real-world example

Studying only from today’s lecture notes in order is like online RL — highly sequential. Flashcards **shuffled** from the whole semester (replay) improve retention and reduce order bias. Same for SGD on neural \(Q\).

---

## The problem with pure online updates

```text
Trajectory: s0 → s1 → s2 → s3 → …
Updates follow a strong temporal chain.
SGD assumes (roughly) diverse, weakly dependent samples.
```

Issues:

1. **Correlation:** consecutive gradients point in similar directions → noisy oscillation  
2. **Non-stationarity:** policy changes → data distribution drifts  
3. **Sample waste:** each transition used once (expensive env)

---

## Experience replay

Store transitions \((s,a,r,s',\mathrm{done})\) in a buffer \(\mathcal{D}\).  
Each learning step, sample a **minibatch** uniformly (classic DQN) and regress to TD targets.

```mermaid
flowchart LR
  ENV --> BUF["Replay buffer D"]
  BUF --> BATCH["sample minibatch"]
  BATCH --> LOSS["TD loss on Q_θ"]
  LOSS --> OPT["optimizer step"]
```

Benefits:

| Benefit | Intuition |
|---------|-----------|
| Decorrelation | Random past states break sequence order |
| Reuse | One real step → many gradient updates |
| Coverage | Mix of older policies’ data (off-policy) |

Cost: still **off-policy** (feeds the deadly triad) — needs other stabilizers.

---

## Replay vs Dyna model

| | Experience replay | Tabular Dyna model |
|--|-------------------|--------------------|
| Stores | Real transitions (multisets) | Compact \(\mathrm{Model}(s,a)\) |
| Samples | Past real \((s,a,r,s')\) | Model-generated \((r,s')\) for past \((s,a)\) |
| Stochasticity | Empirical mixture of real outcomes | Explicit distribution / last sample |
| Deep RL default | Replay | Learned world models (research / advanced) |

Both **reuse experience**. Replay does not invent dynamics; it resamples history.

---

## Buffer design knobs (preview)

| Knob | Effect |
|------|--------|
| Capacity \(N\) | Too small → forgetting; too large → very stale policy data |
| Batch size | Gradient noise vs compute |
| Uniform vs prioritized | Classic vs PER (later optional) |
| Burn-in | Warmup before learning |

---

## Where this shows up in code

Module 07: [`labs/lab_01_replay_buffer.py`](../../07-dqn/labs/lab_01_replay_buffer.py), [`homework/dqn_cartpole.py`](../../07-dqn/homework/dqn_cartpole.py)

```python
buffer.add(s, a, r, s_next, done)
batch = buffer.sample(batch_size)
# train Q on batch with detached TD targets
```

---

## Failure modes

| Bug | Symptom |
|-----|---------|
| Learn with buffer size 1 | Still fully online / correlated |
| Never overwrite old data when full | Memory explosion (need circular buffer) |
| Sample before enough data | Tiny biased batches |
| Store wrong `done` (truncation vs terminal) | Bad bootstraps |

---

## Check yourself

1. Why are consecutive RL transitions a bad pure SGD stream?
2. Name two benefits of experience replay.
3. Does replay make Q-learning on-policy?
4. One difference between replay and a Dyna model?

<details>
<summary>Answers</summary>

1. Strong temporal correlation and non-stationary policy-induced distribution.  
2. Decorrelate updates; reuse rare / expensive experience.  
3. No — data come from past behavior policies.  
4. Replay resamples real stored transitions; Dyna queries a dynamics model (possibly compact) to simulate.

</details>

---

## Module wrap

You can approximate \(q\) with features and see why deep Q-learning needs stabilizers. Next: [Module 07 — DQN](../../07-dqn/theory.md).

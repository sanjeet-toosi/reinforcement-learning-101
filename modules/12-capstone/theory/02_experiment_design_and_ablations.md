# Lesson 2 — Experiment Design & Ablations

← [Choosing an env](./01_choosing_an_env.md) · [Hub](../theory.md) · Next → [Evaluation protocols](./03_evaluation_protocols.md)

---

## Learning objectives

- State a hypothesis before changing code
- Ablate **one** factor at a time against a frozen baseline config
- Log configs so every curve is reproducible
- Avoid “kitchen sink” plots that cannot support a claim

---

## Mental model

Science, not vibes:

\[
\text{Claim} \;\Leftarrow\; \text{Hypothesis} + \text{Controlled comparison} + \text{Fixed eval protocol}
\]

If you change learning rate, network width, *and* remove the target network in one weekend, you learned nothing about the target network.

---

## Template (use this literally)

1. **Baseline config** \(C_0\) — LR, arch, \(\gamma\), buffer size, seeds, commit hash  
2. **Hypothesis:** “Removing X hurts sample efficiency because …”  
3. **Ablation:** \(C_0\) vs \(C_0\) with **only** X changed  
4. **Measure:** same seeds, same eval protocol (Lesson 3)  
5. **Conclude:** support / reject / inconclusive — write it down

```mermaid
flowchart LR
  H[Hypothesis] --> A[Single change]
  A --> R[Runs × seeds]
  R --> C[Compare curves]
  C --> D[Decision]
```

---

## What belongs in \(C_0\)

Write a dataclass or YAML. Minimum fields:

| Field | Why |
|-------|-----|
| `env_id`, `seed` list | Reproducibility |
| Network widths / activation | Architecture confounder |
| `gamma`, `lr`, batch size | Optimization |
| Algorithm-specific (ε schedule, clip \(\varepsilon\), GAE \(\lambda\), sync period) | The knobs you might ablate |
| Eval: `n_eval_episodes`, greedy? | Protocol freeze |

Commit the file. Tag the git commit on every figure.

---

## Good ablation ideas (by module)

| Area | Ablate | Expected story |
|------|--------|----------------|
| DQN | No target net / no replay | Divergence or slow, noisy learning |
| REINFORCE | No baseline / no entropy | Higher variance / premature collapse |
| PPO | \(\varepsilon\in\{0.1,0.2,0.3\}\); epochs \(K\); \(\lambda=0\) vs GAE | Stability vs speed tradeoffs |
| Capstone env | Reward shaping on/off | Did you solve RL or the shaping? |

---

## Plotting discipline

- One question per figure (e.g. “Does target network matter?”)  
- Same x-axis units (env steps, not wall-clock, unless timing is the claim)  
- Show mean ± std across seeds, or median + IQR  
- Caption states \(C_0\) and the single changed key  

Bad caption: “DQN results.”  
Good caption: “CartPole DQN, \(C_0\) vs `sync_every=∞` (no target), 5 seeds, eval every 2k steps.”

---

## Where this shows up

Capstone write-up + [`../deliverables/DELIVERABLES.md`](../deliverables/DELIVERABLES.md).  
Store configs as YAML/JSON or a `dataclass` so reruns are exact.

```python
# Sketch — freeze baseline, clone, flip one flag
cfg = DQNConfig()          # C0
cfg_ablate = DQNConfig(sync_every=10**9)  # only change
```

---

## Failure modes

1. Tuning the ablation until it “looks right”  
2. Different seeds for baseline vs ablation  
3. Reporting only the best seed  
4. Changing eval protocol mid-project  

---

## Check yourself

1. Why change only one factor per ablation?
2. What is a baseline config?
3. Give one PPO ablation worth running.
4. Name two fields that must be identical across compared runs.

<details>
<summary>Answers</summary>

1. Otherwise you cannot attribute the effect.  
2. A frozen hyperparameter + architecture reference all comparisons share.  
3. Clip ε, number of epochs, GAE λ, advantage normalization on/off.  
4. Env, seeds (or seed set), network arch, eval protocol — and ideally everything except the ablated key.

</details>

---

## What’s next

Lesson 3 — evaluate without fooling yourself.

Next → [Evaluation protocols](./03_evaluation_protocols.md)

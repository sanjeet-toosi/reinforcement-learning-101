# Lesson 3 — Evaluation Protocols

← [Experiment design & ablations](./02_experiment_design_and_ablations.md) · [Hub](../theory.md) · Next → [Shipping inference](./04_shipping_inference.md)

---

## Learning objectives

- Separate training noise from eval metrics
- Use multiple seeds and report mean ± spread
- Avoid leaking eval episodes into model selection unfairly
- Declare checkpoint selection rules before peeking

---

## Mental model

Training is stochastic optimization. **Evaluation** is a measurement procedure you define once and refuse to renegotiate.

\[
\text{Final score}
=\mathrm{Agg}_{\mathrm{seeds}}\Big(
\mathrm{Mean}_{e=1}^{N_{\mathrm{eval}}}\big[G^{(e)}\big]
\Big)
\]

under a frozen policy mode (usually greedy / mean action), frozen \(N_{\mathrm{eval}}\), and a frozen checkpoint rule.

---

## Protocol checklist

- [ ] Fix eval episode count (e.g. 20) and deterministic policy mode if applicable
- [ ] Run ≥3 seeds for claims (“works” / “better than”); 5+ preferred for papers-style claims
- [ ] Report mean ± std (or median + IQR) of returns
- [ ] Declare early-stopping / best-ckpt rule **before** peeking
- [ ] Same hardware note if timing matters (optional)
- [ ] Log env steps at each eval so curves align

**Training curve** ≠ **eval score**. Log both.

```mermaid
flowchart TB
  TRAIN[Train seed i] --> CKPT[Select ckpt by predeclared rule]
  CKPT --> EVAL[Eval N episodes]
  EVAL --> AGG[Aggregate across seeds]
```

---

## Checkpoint selection rules (pick one)

| Rule | Pros | Cons |
|------|------|------|
| Last checkpoint | Simple | May catch a collapse |
| Best train return | Easy | Optimistically biased |
| Best periodic eval | Better | Needs held-out eval during training |
| Fixed step budget only | Fairest for sample-efficiency claims | May understate asymptote |

Write the rule in the report *before* you look at final numbers.

---

## Where this shows up in code

```python
def evaluate(policy, env, n_episodes=20, seed=0):
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        g = 0.0
        while not done:
            action = policy.act_greedy(obs)
            obs, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            g += r
        returns.append(g)
    return float(np.mean(returns)), float(np.std(returns))
```

Use a **different** seed stream for eval than for training exploration.

---

## Honesty pitfalls

1. Cherry-picking the best seed only  
2. Tuning hyperparameters on the test seed  
3. Changing eval length until the bar passes  
4. Comparing against an untuned baseline  
5. Reporting smoothed training reward as “solved” without greedy eval  

---

## Solved bars (examples used in this repo)

| Env | Typical “solved” signal |
|-----|-------------------------|
| CartPole-v1 | Mean return ≥ 475 over 100 eval episodes |
| Pendulum-v1 | Higher (less negative) return; report absolute numbers + curves |
| Custom env | **You** define the bar in the report and stick to it |

---

## Check yourself

1. Why multiple seeds?
2. What must you freeze before looking at test performance?
3. Is the training return the metric you report as final performance?
4. Why separate eval seeds from training seeds?

<details>
<summary>Answers</summary>

1. RL variance across seeds is huge; one run is anecdotal.  
2. Selection rules / hyperparameters / eval protocol.  
3. No — report held-out eval under a fixed protocol.  
4. So exploration randomness and eval measurement noise stay disentangled; eval should be a clean probe of the current policy.

</details>

---

## What’s next

Lesson 4 — ship a checkpoint people can run.

Next → [Shipping inference](./04_shipping_inference.md)

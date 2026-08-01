# Lesson 5 — Training Loop (CartPole)

← [DQN loss math](./04_dqn_loss_math.md) · [Hub](../theory.md) · Next → [Common DQN bugs](./06_common_dqn_bugs.md)

---

## Learning objectives

- Assemble the full DQN loop for Gymnasium `CartPole-v1`
- Place ε schedule, warmup, learn frequency, target sync
- Know evaluation protocol (greedy rollouts)
- Choose a sensible starter hyperparameter set

---

## Real-world analogy

Flight training syllabus: fly (collect data) → debrief with shuffled recordings (replay) → update skills (SGD) → occasionally rewrite the checkride rubric (target sync) → test without random exploration (eval).

---

## CartPole facts

| Item | Value |
|------|-------|
| Obs | 4 floats |
| Actions | 2 (left/right) |
| Reward | +1 per step alive |
| Episode ends | Pole/cart out of bounds or length 500 |
| “Solved” (classic) | avg return ≥ 195 over 100 episodes (older Gym); v1 max length 500 |

---

## Full loop pseudocode

```text
env = CartPole-v1
online, target = MLP, MLP; target ← online
buffer = ReplayBuffer(capacity)
opt = Adam(online.parameters(), lr)
ε ← ε_start
global_step ← 0

for episode = 1…E:
    s ← env.reset()
    ep_ret ← 0
    while not done_episode:
        a ← ε-greedy(online, s)
        s', r, terminated, truncated, info ← env.step(a)
        done_boot ← terminated          # NOT truncated
        buffer.add(s, a, r, s', done_boot)
        s ← s'
        ep_ret += r
        global_step += 1

        if len(buffer) ≥ warmup:
            batch ← buffer.sample(B)
            loss ← td_loss(online, target, batch)
            opt.zero_grad(); loss.backward(); opt.step()

        if global_step % sync_every == 0:
            target ← online

        ε ← anneal(ε)

    log(ep_ret)
```

```mermaid
sequenceDiagram
  participant Agent
  participant Env
  participant Buf
  participant Opt
  Agent->>Env: step(a)
  Env-->>Agent: s', r, term, trunc
  Agent->>Buf: add
  Agent->>Buf: sample
  Buf-->>Agent: batch
  Agent->>Opt: loss.backward + step
  Agent->>Agent: maybe sync θ⁻
```

---

## Starter hyperparameters (not sacred)

| Hyperparam | Starter |
|------------|---------|
| MLP | `64–128` hidden, 1–2 layers, ReLU |
| `lr` | `1e-3` |
| `gamma` | `0.99` |
| `batch_size` | `64` |
| `capacity` | `50_000` |
| `warmup` | `1_000` |
| `sync_every` | `200–500` steps |
| `ε` | \(1.0 \to 0.05\) over ~10k–50k steps |
| Train | 300–800 episodes often enough |

---

## Evaluation

Periodically set \(\varepsilon=0\), run \(N\) episodes, report mean return. Do not confuse **training** return (with exploration) with **eval** return.

---

## Where this shows up in code

[`homework/dqn_cartpole.py`](../homework/dqn_cartpole.py) — `train()`, `evaluate()`, `QNetwork`.

---

## Failure modes (loop-level)

| Bug | Symptom |
|-----|---------|
| Learn every episode end only | Too little SGD; slow |
| ε never decays | Noisy returns forever |
| ε=0 from start | No exploration |
| Reset target every step | Unstable targets |
| Log only loss | Loss can rise while return improves — track return |

---

## Check yourself

1. For bootstrap `done`, do you use `terminated` or `truncated`?
2. Why anneal ε?
3. Name three things that happen each env step after warmup.
4. How should you measure “solved”?

<details>
<summary>Answers</summary>

1. `terminated` (true terminal). Still bootstrap on truncation.  
2. Shift from exploration to exploitation as \(Q\) improves.  
3. e.g. store transition; sample batch + optimize; maybe sync target (and ε step).  
4. Greedy evaluation average return over many episodes — not a single lucky train episode.

</details>

---

## What’s next

A mentor’s bug catalog — read before you debug for hours.

Next → [Common DQN bugs](./06_common_dqn_bugs.md)

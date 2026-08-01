# Lesson 2 — Replay Buffer

← [From Q-learning to DQN](./01_from_qlearning_to_dqn.md) · [Hub](../theory.md) · Next → [Target network](./03_target_network.md)

---

## Learning objectives

- Specify the transition tuple stored in \(\mathcal{D}\)
- Implement a **circular** buffer with `add` / `sample` / ` whlen`
- Choose capacity, batch size, and warmup
- Handle `done` flags correctly for bootstrapping later

---

## Real-world example

A dashcam continuously overwrites the oldest footage (circular buffer). Investigators sample random clips (minibatches), not only the last 2 seconds of highway — unless you like highly correlated gradients.

---

## Transition tuple

Store:

\[
\big(s_t,\, a_t,\, r_{t+1},\, s_{t+1},\, d_t\big)
\]

where \(d_t = 1\) if \(s_{t+1}\) is a **true terminal** (episode ended in the MDP sense), else \(0\).

**Gymnasium:** map `terminated` → done for bootstrap; `truncated` → typically **not** done (still bootstrap). Store what your loss expects; be consistent.

---

## Circular buffer mechanics

```text
capacity N
arrays: s[N], a[N], r[N], s2[N], d[N]
idx = 0, size = 0

add(transition):
    write at idx
    idx = (idx + 1) % N
    size = min(size+1, N)

sample(B):
    pick B distinct (or with-replacement) indices in [0, size)
    return batch tensors
```

```mermaid
flowchart LR
  add["add()"] --> slot["slots[idx]"]
  slot --> adv["idx ← (idx+1) mod N"]
  sample["sample(B)"] --> rng["uniform indices < size"]
  rng --> batch["batch of transitions"]
```

---

## Hyperparameters

| Knob | CartPole-ish starting point | Notes |
|------|----------------------------|-------|
| Capacity | \(10^4\)–\(10^5\) | Larger for Atari |
| Batch size | 32–128 | |
| Warmup | learn only when `size ≥ batch` (or ≥ 1k) | Avoid tiny buffers |
| Sample | uniform | PER later optional |

---

## Pseudocode API

```python
class ReplayBuffer:
    def __init__(self, capacity, obs_shape, ...): ...
    def add(self, s, a, r, s_next, done): ...
    def sample(self, batch_size):
        # returns tensors/arrays ready for training
        ...
    def __len__(self): ...
```

Storage dtype tips: `float32` for obs/rewards; `int64` for actions; `float32` or `bool` for done.

---

## Where this shows up in code

[`labs/lab_01_replay_buffer.py`](../labs/lab_01_replay_buffer.py) — implement `ReplayBuffer`.  
Used by [`homework/dqn_cartpole.py`](../homework/dqn_cartpole.py).

---

## Failure modes

| Bug | Symptom |
|-----|---------|
| Never overwrite (`list.append` forever) | RAM death |
| Sample from allocated capacity, not `size` | Garbage zeros early on |
| Shuffle entire buffer each step \(O(N)\) | Slow; sample indices instead |
| `done=True` on truncation | Cuts bootstrap; undervalues |
| Store next_obs wrong shape | Silent train garbage |

---

## Check yourself

1. What five fields does a standard DQN transition store?
2. Why circular overwrite?
3. Should time-limit truncation set `done=1` for the bootstrap mask?
4. When is it safe to start sampling?

<details>
<summary>Answers</summary>

1. \(s,a,r,s',\mathrm{done}\).  
2. Bound memory; keep recent experience.  
3. No — truncation is not MDP termination; usually still bootstrap.  
4. When buffer has at least `batch_size` (often more warmup).

</details>

---

## What’s next

Stabilize the moving TD target with a second network.

Next → [Target network](./03_target_network.md)

# Lesson 5 — PyTorch for RL

← [Markov chains](./04_markov_chains_intuition.md) · [Hub](../theory.md) · Next → Module 01

---

## Learning objectives

- Represent a discrete policy as an `nn.Module` mapping states → logits / probabilities
- Use `torch.distributions` for `sample` and `log_prob`
- Batch trajectory tensors without scrambling time and batch axes
- Know which pieces are NumPy/Gymnasium vs PyTorch

---

## Real-world analogy

Gymnasium is the **physics / rules engine** (step forward in the world).  
PyTorch is the **brain** (policy / value) and the **learning engine** (autograd + optimizer).  
You continually translate: obs (`numpy`) → tensor → action → back to env.

---

## Mental model

```text
obs_np  --torch.as_tensor-->  obs_t
obs_t   --policy-->           logits / dist
dist.sample() --> action_t --> action_np --> env.step
trajectory buffers (lists/tensors) --> loss --> backward --> optimizer
```

Stack constraint for this repo: **PyTorch + Gymnasium + NumPy only**.

---

## Policies as modules

Discrete actions — categorical policy:

```python
import torch
import torch.nn as nn
from torch.distributions import Categorical

class CategoricalPolicy(nn.Module):
    def __init__(self, n_features: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.Tanh(),
            nn.Linear(64, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> Categorical:
        logits = self.net(obs)
        return Categorical(logits=logits)

    def act(self, obs: torch.Tensor):
        dist = self.forward(obs)
        action = dist.sample()
        return action, dist.log_prob(action)
```

Value network: same trunk idea, output dim `1`.

---

## Shape conventions (memorize)

| Tensor | Shape | Notes |
|--------|-------|-------|
| single obs | `(n_features,)` or `(1, n_features)` | batch dim optional |
| batched obs | `(B, n_features)` | |
| logits | `(B, n_actions)` | |
| actions | `(B,)` int64 | discrete |
| log_probs | `(B,)` | |
| trajectory rewards | `(T,)` | one episode |
| padded batch rewards | `(B, T)` | PPO-style |

**Common convention in on-policy PG:** collect \(T\) steps (or variable episodes), then one update.

```python
obs = torch.as_tensor(obs_np, dtype=torch.float32)
if obs.ndim == 1:
    obs = obs.unsqueeze(0)  # (1, n_features)
```

---

## Interaction loop (one episode)

```python
obs, _ = env.reset()
done = False
log_probs, rewards = [], []
while not done:
    obs_t = torch.as_tensor(obs, dtype=torch.float32)
    dist = policy(obs_t)
    action = dist.sample()
    log_probs.append(dist.log_prob(action))
    obs, reward, terminated, truncated, _ = env.step(int(action.item()))
    done = terminated or truncated
    rewards.append(reward)
```

Gymnasium API note: `terminated` vs `truncated` — both end the episode for bootstrapping purposes differently in TD (Module 04+). For pure MC returns, either ends the sum.

---

## Building a loss from a trajectory

REINFORCE sketch (Module 08 will derive it):

```python
# returns[t] = G_t, shape (T,)
log_probs_t = torch.stack(log_probs)          # (T,)
returns_t = torch.as_tensor(returns, dtype=torch.float32)
loss = -(log_probs_t * returns_t).sum()       # or mean
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

---

## Device & dtype habits

- CartPole-scale work: CPU + `float32` is fine
- Cast env floats explicitly; NumPy defaults can be `float64`
- Actions for Discrete spaces: Python `int` for `env.step`

```python
action_np = int(action.detach().cpu().item())
```

---

## Where this shows up in code

| Later topic | PyTorch piece |
|-------------|----------------|
| DQN | `Q` network, `gather` on actions, target net copy |
| REINFORCE / A2C / PPO | `Categorical` / `Normal`, `log_prob`, entropy |
| Advantage normalization | tensor ops on `(T,)` or `(B,T)` |

Tabular Modules 01–05 often stay in **NumPy**; the habits here still apply when you “graduate” to function approximation.

---

## Failure modes / common bugs

1. **`env.step(tensor)`** — must pass a plain Python int / ndarray the space expects.
2. **Forgetting `unsqueeze(0)`** — `Linear` expects `(B, F)`; `(F,)` can mis-broadcast depending on layer.
3. **`log_prob` of wrong action type** — needs `long` for Categorical.
4. **Keeping lists of tensors that already require grad across many updates** — leak graphs; stack once per update, then clear.
5. **Evaluating policy with dropout/train mode** — call `policy.eval()` / `train()` appropriately (and `torch.no_grad` for pure rollout eval).
6. **Mixing `terminated` bootstrap**: treat truncated as non-terminal for value bootstrap (later); wrong handling biases TD.

---

## Pseudocode — tiny training step

```text
collect episode with π_θ, store log π(a_t|s_t) and r_t
compute returns G_t from rewards
loss ← - sum_t log π(a_t|s_t) * G_t
zero_grad; backward; optimizer.step
```

---

## Check yourself

1. What is the shape of `Categorical(logits)` logits for a batch of 8 CartPole obs?
2. Why convert actions with `int(action.item())` before `env.step`?
3. Name one tensor that should often be `.detach()`ed in an advantage loss.
4. What three libraries does this repo allow for agent code?

<details>
<summary>Answers</summary>

1. `(8, 2)` — CartPole has 2 discrete actions.  
2. Gymnasium Discrete expects a Python int (or 0-d array), not a live autograd tensor object.  
3. The baseline / value prediction used as a constant in \(G - v(s)\), or TD targets.  
4. PyTorch, Gymnasium, NumPy.

</details>

---

## What’s next

You are ready for **Module 01 — MDPs & Returns**: formal states, actions, rewards, discounting, and value functions.

Hub → [theory.md](../theory.md) · Course → [`modules/01-mdps-and-returns/`](../../01-mdps-and-returns/)

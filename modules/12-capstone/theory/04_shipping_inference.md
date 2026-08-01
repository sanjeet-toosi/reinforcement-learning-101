# Lesson 4 — Shipping Inference

← [Evaluation protocols](./03_evaluation_protocols.md) · [Hub](../theory.md)

---

## Learning objectives

- Save / load policy weights with enough metadata to reproduce rollouts
- Write a tiny inference script that does **not** need the training loop
- Demo deterministically when possible

---

## Artifact contents

| Item | Why |
|------|-----|
| `policy.pt` / `ckpt.pt` | Weights |
| `config.json` | Env id, obs/action dims, arch |
| `normalize_stats.npz` (if any) | Obs normalization at train time |
| `README` snippet | How to run demo |

```python
torch.save({"actor": actor.state_dict(), "config": config}, "ckpt.pt")
# inference
ckpt = torch.load("ckpt.pt", map_location="cpu", weights_only=False)
actor.load_state_dict(ckpt["actor"])
actor.eval()
```

```mermaid
flowchart LR
  TRAIN[Training] --> CKPT[ckpt.pt]
  CKPT --> INF[inference.py]
  INF --> DEMO[Rollout / video]
```

---

## Inference loop

```python
@torch.no_grad()
def act(obs):
    logits_or_mean = actor(torch.as_tensor(obs, dtype=torch.float32))
    # discrete: argmax; continuous: mean (no sample) for demo
    return action
```

Record a gif with `env.render()` + imageio if you want a portfolio artifact.

---

## Where this shows up

[`../deliverables/DELIVERABLES.md`](../deliverables/DELIVERABLES.md) — inference script checkbox.  
Project 4 expects a runnable demo path.

---

## Check yourself

1. What breaks if you forget obs normalization stats at inference?
2. Should inference call `optimizer.step`?
3. Name two files worth shipping besides weights.

<details>
<summary>Answers</summary>

1. Policy sees differently scaled inputs → garbage actions.  
2. No — pure eval forward.  
3. Config, normalization stats, run instructions / seed.

</details>

---

## What’s next

Complete [`../deliverables/DELIVERABLES.md`](../deliverables/DELIVERABLES.md) and the defense quiz.

**Curriculum:** return to [exams](../../../exams/) when ready.

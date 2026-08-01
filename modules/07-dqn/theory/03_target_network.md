# Lesson 3 — Target Network

← [Replay buffer](./02_replay_buffer.md) · [Hub](../theory.md) · Next → [DQN loss math](./04_dqn_loss_math.md)

---

## Learning objectives

- Motivate a lagging copy \(\theta^-\) for TD targets
- Distinguish **hard sync** vs **soft update**
- State what must *not* receive gradients
- Predict failure when \(\theta^-\) never updates or updates every step

---

## Real-world example

Grading essays with a rubric that you rewrite after every sentence you read — your standard drifts mid-stack. Better: freeze the rubric for a packet of essays, then revise (**hard sync** every \(C\) steps).

---

## The moving-target problem

If

\[
y = r + \gamma \max_{a'} Q_\theta(s',a')
\]

uses the **same** \(\theta\) you optimize, every gradient step moves both prediction and target. Feedback can amplify (deadly triad).

DQN computes:

\[
y = r + \gamma \max_{a'} Q_{\theta^-}(s',a')
\]

with \(\theta^-\) held fixed for many steps.

```mermaid
flowchart LR
  th["θ online — trained every step"]
  tm["θ⁻ target — frozen"]
  th -->|every C steps copy| tm
  tm --> y["TD target y"]
  th --> pred["Q_θ(s,a)"]
  y --> loss["loss(pred, y)"]
  pred --> loss
```

---

## Hard sync (classic DQN)

Every \(C\) environment steps (or gradient steps):

\[
\theta^- \leftarrow \theta
\]

CartPole: try \(C \in [100, 1000]\). Atari papers used thousands.

```python
if global_step % target_sync == 0:
    target_net.load_state_dict(online_net.state_dict())
```

---

## Soft update (common variant)

Every step:

\[
\theta^- \leftarrow \tau \theta + (1-\tau)\theta^-
\]

with small \(\tau\) (e.g. \(0.005\)–\(0.01\)). Smoother; used in DDPG/TD3-style codebases too.

```python
for p, tp in zip(online.parameters(), target.parameters()):
    tp.data.copy_(tau * p.data + (1 - tau) * tp.data)
```

---

## Gradient rules

| Network | Gradients? |
|---------|------------|
| Online \(Q_\theta\) | Yes |
| Target \(Q_{\theta^-}\) | **No** — `torch.no_grad()` / `detach` |

Target params update only via copy/polyak, never `loss.backward()` into \(\theta^-\).

---

## Ablation intuition (mini-project)

| Setting | Typical effect |
|---------|----------------|
| Normal sync | Stable-ish learning |
| Never sync \(\theta^-\) | Targets stale forever → poor / stuck |
| \(\theta^-=\theta\) every step | Often unstable / slower on harder envs |
| Sync too rare | Slow adaptation to improved \(Q\) |

CartPole can sometimes succeed without a target net — **do the ablation anyway**; Atari-scale problems punish you.

---

## Where this shows up in code

[`homework/dqn_cartpole.py`](../homework/dqn_cartpole.py): `target_net`, `sync_target()`.

---

## Failure modes

| Bug | Symptom |
|-----|---------|
| Forgot to sync ever | Learning plateaus with wrong scale |
| Target net in `train()` with BN weirdness | Rare on MLP; still keep `eval`/`no_grad` for targets |
| Soft update \(\tau=1\) | Equivalent to always-online target |
| Accidentally optimize target params | Two nets chase each other |

---

## Check yourself

1. Why introduce \(\theta^-\)?
2. Write the hard-sync rule.
3. Should `loss.backward()` flow into the target net?
4. What goes wrong if you never update \(\theta^-\)?

<details>
<summary>Answers</summary>

1. Keep TD targets from moving every online step — stabilize bootstrap.  
2. Every \(C\) steps, \(\theta^- \leftarrow \theta\).  
3. No.  
4. Targets frozen at initialization quality — agent cannot improve backups.

</details>

---

## What’s next

Put replay + target together into the exact loss.

Next → [DQN loss math](./04_dqn_loss_math.md)

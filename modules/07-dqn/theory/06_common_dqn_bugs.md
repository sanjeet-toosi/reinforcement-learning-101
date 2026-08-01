# Lesson 6 — Common DQN Bugs

← [Training loop](./05_training_loop_cartpole.md) · [Hub](../theory.md)

---

## Learning objectives

- Recognize failure **symptoms** and map them to causes
- Debug reward scaling, γ, done masks, target sync, and shapes
- Build a personal checklist before blaming “RL is unstable”

---

## Mentor framing

When DQN fails, it is usually **plumbing**, not mysticism. Work the checklist top to bottom.

---

## Bug catalog

### 1. Target network never synced

| | |
|--|--|
| **Symptom** | Loss may look OK early; policy never improves; targets frozen at init |
| **Cause** | Forgot `load_state_dict` / sync condition wrong |
| **Fix** | Log `sync` events; assert θ⁻ changes |

### 2. Target = online every step (no lag)

| | |
|--|--|
| **Symptom** | Oscillating Q, brittle training (worse on harder envs) |
| **Cause** | Sync every step or compute \(y\) with online net |
| **Fix** | Restore lagging \(\theta^-\); `no_grad` |

### 3. Gradients flow into the target

| | |
|--|--|
| **Symptom** | Weird instability; both nets update from loss |
| **Cause** | No `torch.no_grad()` / `detach` on \(y\) |
| **Fix** | Targets constant w.r.t. autograd |

### 4. Wrong `done` / truncation handling

| | |
|--|--|
| **Symptom** | Undervalues long CartPole episodes; learns to die early |
| **Cause** | `done = terminated or truncated` used in bootstrap mask |
| **Fix** | Bootstrap mask uses `terminated` only |

### 5. Gamma misuse

| | |
|--|--|
| **Symptom** | \(\gamma=0\): myopic twitching; \(\gamma\ge 1\): exploding Q |
| **Cause** | Typo / confusion with MC |
| **Fix** | CartPole: \(\gamma\approx 0.99\) |

### 6. Reward scaling / learning rate mismatch

| | |
|--|--|
| **Symptom** | Loss NaNs; Q magnitudes \(10^6\); no learning |
| **Cause** | Huge rewards × high lr × MSE |
| **Fix** | Scale/clip rewards; lower lr; Huber loss |

### 7. Action indexing bugs

| | |
|--|--|
| **Symptom** | Runtime shape errors or learns nothing |
| **Cause** | `gather` dim wrong; actions float; squeeze mistakes |
| **Fix** | Assert shapes after each line once |

### 8. Replay sampling empty / zeros

| | |
|--|--|
| **Symptom** | Crash or trains on zeros |
| **Cause** | Sample before warmup; index into unused capacity |
| **Fix** | `assert len(buffer) ≥ batch_size` |

### 9. ε schedule broken

| | |
|--|--|
| **Symptom** | Random forever or greedy forever |
| **Cause** | Decay not applied / decays in one step |
| **Fix** | Log ε; plot vs steps |

### 10. Evaluating with training ε

| | |
|--|--|
| **Symptom** | “Agent is bad” unfairly |
| **Cause** | Report noisy exploratory returns only |
| **Fix** | Separate greedy eval |

---

## ASCII triage flowchart

```text
Returns flat ~20?
  ├─ ε stuck at 1.0? → fix schedule
  ├─ buffer never learning? → warmup / optimize call
  ├─ θ⁻ never syncs? → sync bug
  ├─ done mask kills bootstrap? → terminated vs truncated
  └─ Q values NaN? → lr / reward / grad clip

Returns OK train, bad eval?
  └─ measuring with ε>0? → greedy eval

Works without target net on CartPole?
  └─ still implement + ablate — luck ≠ understanding
```

---

## Where this shows up

- Mini-project ablations: [`../mini_project/README.md`](../mini_project/README.md)  
- Homework: [`../homework/dqn_cartpole.py`](../homework/dqn_cartpole.py)

---

## Check yourself

1. Name two bugs that specifically involve \(\theta^-\).
2. Why is `done = terminated or truncated` dangerous for CartPole?
3. What should you plot besides loss?
4. Give one reward-scaling failure mode.

<details>
<summary>Answers</summary>

1. Never syncing; syncing every step / using online net for \(y\); grads into target.  
2. Time-limit truncation would zero bootstrap at step 500 even though the MDP could continue — distorts values.  
3. Episode return (train + greedy eval); ε; maybe Q mean magnitude.  
4. Huge rewards → huge TD errors → NaNs / exploding weights with MSE + large lr.

</details>

---

## Module wrap

You now have the theory for a complete DQN. Implement the buffer lab, finish the CartPole homework, run ablations, then take the quiz.

**Next course beat:** [Module 08 — Policy Gradients](../../08-policy-gradients/theory.md) (a different way to optimize policies without a greedy \(\max_a Q\)).

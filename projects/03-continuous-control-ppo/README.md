# Project 03 — Continuous Control with PPO

**Outcome:** Implement PPO (clipped surrogate + GAE) and train a policy on Gymnasium **`Pendulum-v1`** (default continuous-control path). Report learning curves and evaluation returns.

Stack: **PyTorch + Gymnasium**. **No MuJoCo required** for the core path.

---

## Goals

1. Implement an Actor–Critic suitable for continuous actions (Gaussian policy is the usual choice on Pendulum).
2. Implement PPO: ratio \(r_t(\theta)\), clipped objective, value loss, optional entropy bonus.
3. Compute advantages with **GAE(\(\lambda\))**.
4. Train on `Pendulum-v1` until returns improve substantially and stabilize (see acceptance).
5. (Optional stretch) Try a MuJoCo-style locomotion task such as `HalfCheetah-v4` / `HalfCheetah-v5` **only if** you have the compute and deps — not required to pass this project.

---

## Required modules

| Module | Why |
|--------|-----|
| [08 — Policy gradients](../../modules/08-policy-gradients/) | Likelihood-ratio foundation |
| [09 — Actor–Critic](../../modules/09-actor-critic/) | Advantage actor–critic |
| [10 — PPO](../../modules/10-ppo/) | Clipping, GAE, training checklist |

---

## Default env: Pendulum-v1

- Continuous action in \([-2, 2]\) (torque).
- Dense reward; episodic (fixed horizon).
- Ideal for verifying PPO math without MuJoCo install pain.

**Acceptance (core path):**

- [ ] Training curve shows clear improvement from random baseline
- [ ] Eval mean return is competitive for your seed budget (document the number; aim for strong negative → near \(-200\) or better as a common aspirational band — report what you hit and with how many env steps)
- [ ] Clipping ε, GAE \(\lambda\), and epochs/minibatches are explicit hyperparameters
- [ ] You can point to the code lines implementing the clipped surrogate

---

## Optional stretch: HalfCheetah

`HalfCheetah` (MuJoCo) is a **compute-aware stretch**, not a gate:

- Only attempt after Pendulum is solid.
- Expect longer runs, more hyperparameter sensitivity, and extra system deps.
- If you skip it, you still complete Project 03.

---

## Deliverables

| File | Role |
|------|------|
| `ppo.py` | Policy/value nets, GAE, PPO update |
| `train.py` | Rollout collection + training loop + curves |
| `evaluate.py` | Deterministic or mean-action eval |
| `CHECKLIST.md` | Sign-off |

---

## Suggested structure

```text
projects/03-continuous-control-ppo/
├── README.md
├── CHECKLIST.md
├── ppo.py
├── train.py
├── evaluate.py
├── checkpoints/
└── plots/
```

---

## How to work

1. Get a Gaussian actor + critic rolling out on Pendulum (even REINFORCE-style) before adding clipping.
2. Implement GAE carefully (bootstrap at horizon / truncated steps).
3. Add PPO epochs over minibatches; watch KL / clip fraction as sanity metrics.
4. Only then scale timesteps or try HalfCheetah.

Stubs raise `NotImplementedError` — replace them with working code.

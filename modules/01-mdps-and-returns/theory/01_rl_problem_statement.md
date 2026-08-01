# Lesson 1 — The RL Problem Statement

← [Theory hub](../theory.md) · Next → [MDP tuple](./02_mdp_tuple.md)

---

## Learning objectives

- Describe the agent–environment interaction loop
- State the reward hypothesis and what “solving” an RL problem means
- Contrast RL with supervised and unsupervised learning
- Identify observations vs states (and when the distinction hurts)

---

## Real-world analogy

You learn to ride a bike **by trying**, not from a dataset of labeled “correct torques.”  
Feedback arrives as **falling / not falling / going forward** — delayed, noisy, sequential.  
That is reinforcement learning: learning from **evaluative** feedback over time.

---

## The interaction loop

At each time \(t = 0,1,2,\ldots\):

1. Agent observes state \(S_t\) (or observation \(O_t\))
2. Agent selects action \(A_t\)
3. Environment returns reward \(R_{t+1}\) and next state \(S_{t+1}\)

```text
          A_t
   Agent ------> Environment
          ^           |
          |           |  R_{t+1}, S_{t+1}
          +-----------+
```

```mermaid
sequenceDiagram
  participant Ag as Agent
  participant Env as Environment
  Ag->>Env: A_t
  Env->>Ag: R_{t+1}, S_{t+1}
```

Gymnasium encodes this as:

```python
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)
```

---

## What is being optimized?

The agent wants to maximize **expected cumulative reward** (return) — formalized in Lesson 4:

\[
J(\pi) = \mathbb{E}_\pi\big[G_0\big]
\]

A **policy** \(\pi\) is the agent’s behavior rule. “Solving” usually means finding \(\pi_*\) (or \(q_*\)) that maximizes \(J\), or coming close enough in a given env.

### Reward hypothesis (Sutton & Barto)

> All goals can be described by the maximization of expected cumulative reward.

Designing \(R\) is part of the problem. Sparse rewards (0 until goal) vs dense shaping change learning difficulty — not the formal MDP math.

---

## RL vs other learning

| | Supervised | Unsupervised | Reinforcement |
|--|------------|--------------|---------------|
| Feedback | labeled \(y\) | none / structure | scalar reward |
| Data | i.i.d. pairs | i.i.d. points | **dependent** trajectory |
| Action effect | none on data | none | **changes next states** |
| Credit | immediate label | — | **delayed** reward |

The dependence + credit assignment is why RL needs returns, Bellman equations, and exploration.

---

## Agent components (vocabulary)

| Piece | Role |
|-------|------|
| Policy \(\pi\) | behavior — map states to actions (or distributions) |
| Value function | predict expected return from a state / state-action |
| Model \(P,R\) | optional — predict env dynamics (planning / DP) |

**Model-free** methods learn \(\pi\) or values from samples without an explicit \(P\).  
**Model-based** methods use or learn \(P\) (Module 02 DP assumes \(P\) known; Module 05 learns a model).

---

## State vs observation

- **State** \(S_t\): Markov sufficient summary of history
- **Observation** \(O_t\): what sensors provide (may be partial)

If \(O_t\) is not Markov, the process is a **POMDP**. Deep RL often feeds stacked frames / RNNs as a hacky state. In this course’s tabular Gridworld, **observation = state**.

```text
Fully observed Gridworld:  agent sees (row, col)  → Markov
CartPole:                 agent sees 4-vector     ≈ Markov for the task
Atari raw pixels:         single frame            not Markov (need velocity…)
```

---

## Exploration vs exploitation (preview)

To maximize reward you must **exploit** what looks best — but to know what is best you must **explore**.  
ε-greedy, soft policies, intrinsic rewards — later modules. For now: random policies are valid \(\pi\) and useful for data collection.

---

## Where this shows up in code

```python
# Every lab's outer loop is this skeleton
obs, _ = env.reset(seed=0)
total = 0.0
for t in range(max_steps):
    a = policy(obs)                      # your brain
    obs, r, term, trunc, _ = env.step(a) # the world
    total += r
    if term or trunc:
        break
```

No learning yet — Module 01 first makes \(r\) sequences into **returns** and envs into **MDPs**.

---

## Failure modes / common bugs

1. **Reward hacking** — optimize the letter of \(R\), not the intent (boat race, score loops).
2. **Treating RL like supervised learning on expert actions** — imitation is related but different.
3. **Ignoring `terminated` vs `truncated`** — time limits are not natural terminals for bootstrapping.
4. **Non-Markov observations** — learning looks unstable because the “state” lies.
5. **Changing \(R\) mid-comparison** — you are solving a different MDP.

---

## Check yourself

1. What three things does the environment return after an action (conceptually)?
2. What does the agent maximize?
3. Why is RL harder than supervised learning even with “lots of data”?
4. Give one example of observation ≠ Markov state.

<details>
<summary>Answers</summary>

1. Next state (or obs), reward, and whether the episode ended (plus info).  
2. Expected cumulative reward / expected return under its policy.  
3. Data are dependent; actions affect future data; rewards are delayed/evaluative.  
4. A single Atari frame without velocity; a robot without joint velocities; poker without hidden cards.

</details>

---

## What’s next

Lesson 2 packs the environment into the mathematical **MDP tuple**.

Next → [MDP tuple](./02_mdp_tuple.md)

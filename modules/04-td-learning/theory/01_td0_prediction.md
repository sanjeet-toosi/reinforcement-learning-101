# Lesson 1 — TD(0) Prediction

← [Theory hub](../theory.md) · Next → [n-step TD](./02_nstep_td.md)

---

## Learning objectives

- State why TD can update **before** the episode ends
- Derive the TD(0) update and the TD error \(\delta_t\)
- Contrast MC (unbiased, high variance, episodic) with TD (biased, lower variance, online)
- Identify terminal-state handling: \(V(\text{terminal}) = 0\)

---

## Real-world examples

### 1. Weather forecast that updates mid-day

Monte Carlo: wait until midnight, measure the full day’s temperature integral, then update your model.  
TD: at noon, take “morning observation + forecast for afternoon” as a stand-in for the full day — update now, refine later.

### 2. Stock trader marking-to-market

You do not wait until year-end to know if a position was good. You mark to a **bootstrap estimate** (current market price) every day. TD does the same for value functions.

### 3. Game score with remaining time

Chess engines evaluate a position mid-game using a heuristic of future value — not by waiting for checkmate every training sample. TD formalizes that habit.

---

## Mental model

```text
MC target:   G_t = R_{t+1} + γ R_{t+2} + γ² R_{t+3} + …
TD target:   R_{t+1} + γ V(S_{t+1})     ← "reward now + my current guess of the rest"
```

**Bootstrapping** = using your own estimate \(V\) inside the update target.

```mermaid
flowchart LR
  Rt["R_{t+1}"] --> tgt["TD target"]
  Vsp["γ V(S_{t+1})"] --> tgt
  tgt --> delta["δ_t = target − V(S_t)"]
  delta --> upd["V(S_t) ← V(S_t) + α δ_t"]
```

---

## Setup

Policy evaluation: estimate \(v_\pi(s)\) for a **fixed** \(\pi\).

Bellman expectation (truth):

\[
v_\pi(s) = \mathbb{E}_\pi\big[ R_{t+1} + \gamma v_\pi(S_{t+1}) \mid S_t = s \big]
\]

MC approximates the expectation with a full-return sample \(G_t\).  
TD(0) approximates the **inner** \(v_\pi(S_{t+1})\) with the current table \(V(S_{t+1})\).

---

## The TD(0) update

After observing \((S_t, A_t, R_{t+1}, S_{t+1})\):

\[
\boxed{V(S_t) \leftarrow V(S_t) + \alpha \big[ R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \big]}
\]

Define the **TD error**:

\[
\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)
\]

Then \(V(S_t) \leftarrow V(S_t) + \alpha\,\delta_t\).

If \(S_{t+1}\) is terminal, set \(V(S_{t+1}) = 0\) (by definition; no future return).

---

## Algorithm (tabular TD(0) prediction)

```text
Input: π, α, γ
Initialize V(s) arbitrarily (e.g. 0), V(terminal) = 0

for each episode:
    S ← initial state
    while S is not terminal:
        A ← action from π(·|S)
        R, S' ← env.step(A)
        V(S) ← V(S) + α [ R + γ V(S') − V(S) ]
        S ← S'
```

---

## MC vs TD (prediction)

| Property | Monte Carlo | TD(0) |
|----------|-------------|-------|
| Target | \(G_t\) (full return) | \(R+\gamma V(S')\) |
| Unbiased for \(v_\pi\)? | Yes (given enough visits under \(\pi\)) | No (bootstrap bias until \(V\) converges) |
| Variance | High (full trajectory noise) | Lower (one-step noise) |
| Needs episode end? | Yes (usual first-visit / every-visit) | No — online |
| Uses Markov structure | Weakly (treats \(G_t\) as black box) | Strongly (Bellman backup) |

ASCII spectrum (more in Lesson 2):

```text
TD(0)  —— n-step ——  ……  —— MC (∞-step)
low var / bias        ←→        high var / unbiased
```

---

## Tiny walkthrough

Two-state MDP: \(A \to B \to Terminal\). Rewards: \(A\to B\) gives \(0\), \(B\to T\) gives \(+1\). \(\gamma=1\), \(\alpha=1\) (toy).

Start: \(V(A)=V(B)=0\).

1. Transition \(B \to T\), \(R=1\):  
   \(V(B) \leftarrow 0 + 1\cdot[1 + 1\cdot 0 - 0] = 1\)
2. Later \(A \to B\), \(R=0\):  
   \(V(A) \leftarrow 0 + 1\cdot[0 + 1\cdot V(B) - 0] = 1\)

After one path, \(V\) already looks like the true values. MC would have needed the full return from \(A\) in one shot — same answer here, but TD could have updated \(V(B)\) from **any** visit to \(B\), even mid-episode.

---

## Failure modes

| Bug | Symptom | Fix |
|-----|---------|-----|
| Forget \(V(\text{terminal})=0\) | Values explode or never settle | Mask bootstrap: `not done` |
| Use \(\gamma\) wrong (e.g. \(\gamma=0\)) | Learns only immediate reward | Check discount in target |
| Update after episode with stale \(S'\) | Off-by-one state | Update on every transition |
| \(\alpha\) too large | Oscillation | Decay \(\alpha\) or shrink |
| Evaluating wrong policy | \(V\) matches a different \(\pi\) | Log actions; fix policy |

**Gymnasium gotcha:** `terminated` vs `truncated`. For the bootstrap:

```python
# bootstrap only if the episode can continue in the MDP sense
bootstrap = (not terminated)  # truncated → still bootstrap with V(s')
target = r + gamma * V[s_next] * float(bootstrap)
```

Truncation (time limit) is **not** a true terminal state — still bootstrap.

---

## Where this shows up in code

| Concept | In this repo |
|---------|--------------|
| TD(0) loop | [`labs/lab_01_td0.py`](../labs/lab_01_td0.py) |
| Same \(\delta\) idea for control | SARSA / Q-learning homework |
| Neural TD target | Module 07 DQN loss |

Sketch:

```python
# V: np.ndarray shape (n_states,)
delta = r + gamma * V[s_next] * (0.0 if terminated else 1.0) - V[s]
V[s] += alpha * delta
```

---

## Check yourself

1. Write the TD(0) update in one line.
2. Why is TD called a **bootstrap** method?
3. Name one advantage of TD over MC for continuing tasks.
4. If the env hits a time-limit truncation, should you set the bootstrap to 0?

<details>
<summary>Answers</summary>

1. \(V(S) \leftarrow V(S) + \alpha[R + \gamma V(S') - V(S)]\) (with \(V(\text{terminal})=0\)).  
2. The target uses the current estimate \(V(S')\) instead of only sampled rewards.  
3. Updates every step without waiting for episode termination; works when episodes are long or infinite.  
4. No — truncation is not MDP termination; still bootstrap with \(V(S')\). Only `terminated` zeros the bootstrap.

</details>

---

## What’s next

Lesson 2 generalizes the one-step target to n-step returns — the bridge from TD(0) to Monte Carlo.

Next → [n-step TD](./02_nstep_td.md)

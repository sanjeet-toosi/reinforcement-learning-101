# Lesson 1 — From Q-learning to DQN

← [Theory hub](../theory.md) · Next → [Replay buffer](./02_replay_buffer.md)

---

## Learning objectives

- Rewrite tabular Q-learning as regression onto a TD target
- Replace the table with \(Q_\theta(s)\) (vector of action values)
- List the two DQN stabilizers: replay + target network
- Know what stays the same: off-policy max Bellman backup

---

## Real-world example

Upgrading from a paper spreadsheet of city distances to a neural travel-time predictor. Same question (“best next road?”), new representation. Without freezing a “reference map” and shuffling past trips, the neural version oscillates.

---

## Tabular Q-learning as regression

Update:

\[
Q(s,a) \leftarrow Q(s,a) + \alpha\big(y - Q(s,a)\big), \quad
y = r + \gamma \max_{a'} Q(s',a')
\]

That is one step of minimizing \(\big(y - Q(s,a)\big)^2\) for a single cell. DQN minimizes the same error with SGD on network weights.

---

## Neural action-value network

Input: state \(s\) (CartPole: 4 dims).  
Output: \(|\mathcal{A}|\) values — \(Q_\theta(s,a)\) for each discrete action.

```text
s  →  MLP  →  [Q(s,0), Q(s,1), …]
policy: ε-greedy over these logits-of-value (not probabilities — values)
```

```mermaid
flowchart LR
  s["state s"] --> net["Q_θ MLP"]
  net --> q0["Q(s,0)"]
  net --> q1["Q(s,1)"]
  q0 --> eg["ε-greedy"]
  q1 --> eg
  eg --> a["action a"]
```

---

## What breaks if you naively deep-ify

From Module 06 deadly triad:

| Issue | Naive deep Q-learning |
|-------|------------------------|
| Correlated stream | Consecutive Atari/CartPole frames |
| Moving bootstrap target | \(y\) depends on same \(\theta\) you update |
| Off-policy max | Still \(\max_{a'} Q_\theta(s',a')\) |

**DQN’s answer (Mnih et al.):**

1. **Experience replay** — sample minibatches from a buffer  
2. **Target network** — compute \(y\) with lagging \(\theta^-\)

---

## Algorithm sketch (high level)

```text
Initialize θ, θ⁻ ← θ, empty replay D
for step = 1…N:
    act ε-greedy with Q_θ
    store (s,a,r,s',done) in D
    sample batch from D
    y = r + γ max_a' Q_{θ⁻}(s',a') · (1-done)
    loss = MSE(Q_θ(s,a), y)   # y constant w.r.t. θ
    gradient step on θ
    every C steps: θ⁻ ← θ
```

Same Bellman optimality backup as Module 04 Q-learning — new plumbing.

---

## CartPole vs Atari (scope)

| | CartPole (this module) | Atari (read / Project 2 optional) |
|--|------------------------|-------------------------------------|
| Observation | 4 floats | pixels / frame stack |
| Network | small MLP | CNN |
| Reward scale | small integers | often clipped |
| Loss math | identical | identical |

---

## Where this shows up in code

| Piece | File |
|-------|------|
| Full agent | [`homework/dqn_cartpole.py`](../homework/dqn_cartpole.py) |
| Buffer only | [`labs/lab_01_replay_buffer.py`](../labs/lab_01_replay_buffer.py) |

---

## Failure modes

| Belief | Fix |
|--------|-----|
| “DQN is a new algorithm unrelated to Q-learning” | It *is* Q-learning with FA + engineering |
| Softmax over Q as policy without ε | Wrong; use ε-greedy on Q values |
| Skip stabilizers “because CartPole is easy” | May work by luck; ablations teach otherwise |

---

## Check yourself

1. Write the tabular Q-learning target \(y\).
2. What does the DQN network output for a state?
3. Name the two classic DQN stabilizers.
4. Is DQN on-policy or off-policy?

<details>
<summary>Answers</summary>

1. \(y=r+\gamma\max_{a'}Q(s',a')\) (or \(y=r\) if terminal).  
2. A vector of action-values \(Q_\theta(s,\cdot)\).  
3. Experience replay; target network.  
4. Off-policy (behavior ε-greedy / replay; target greedy max).

</details>

---

## What’s next

Lesson 2: implement the buffer correctly — shapes, circular overwrite, sampling.

Next → [Replay buffer](./02_replay_buffer.md)

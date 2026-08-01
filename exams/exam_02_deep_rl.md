# Exam 02 — Deep RL (DQN / Policy Gradients / Actor–Critic)

**Time:** 75 minutes · **Pass:** ≥ 80% · **Total:** 50 points  
**Closed book.** Related: [Module 07](../modules/07-dqn/), [08](../modules/08-policy-gradients/), [09](../modules/09-actor-critic/), [Project 02](../projects/02-cartpole-dqn/).

---

## Part A — Math (18 points)

### A1. DQN loss (6 pts)

Write the DQN regression target \(y_i\) for a transition \((s,a,r,s',d)\) with online parameters \(\theta\) and target parameters \(\theta^-\). Then write the loss \(L(\theta)\) for a mini-batch (MSE form is fine).

### A2. Policy gradient theorem sketch (6 pts)

For an episodic objective \(J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta}[G(\tau)]\), write the score-function (likelihood-ratio) form of \(\nabla_\theta J\) used by REINFORCE (expectation of return times \(\nabla \log \pi\)). You do not need a full proof.

### A3. Advantage (6 pts)

Define \(A^\pi(s,a)\) in terms of \(q^\pi\) and \(v^\pi\). Why does subtracting a state-dependent baseline not (in theory) bias the policy gradient?

---

## Part B — Conceptual (16 points)

### B1. Deadly triad (5 pts)

Name the three ingredients of the deadly triad. Which two DQN components most directly mitigate instability from function approximation + bootstrapping + off-policy data?

### B2. Replay buffer (5 pts)

Give two distinct benefits of a replay buffer for DQN-style learning.

### B3. Actor–Critic roles (6 pts)

In a one-step actor–critic, what does the critic estimate, and how does the actor use it? One failure mode if the critic is badly wrong early in training?

---

## Part C — What’s wrong with this code? (16 points)

### C1. DQN target network (8 pts)

```python
q_next = policy_net(next_obs).max(dim=1).values.detach()
td_target = rewards + gamma * (1 - dones) * q_next
loss = F.mse_loss(policy_net(obs).gather(1, actions), td_target)
# every step:
target_net.load_state_dict(policy_net.state_dict())
```

Name the main design mistake (assuming the rest is tensor-shape-correct). What should change?

### C2. REINFORCE sign / discount (8 pts)

```python
log_probs, rewards = [], []
# ... collect episode into log_probs[t], rewards[t] ...
G = 0
loss = 0
for log_p, r in zip(log_probs, rewards):  # forward in time
    G = r + gamma * G
    loss += -log_p * G
loss.backward()
```

Identify **two** problems with this return computation / loss accumulation relative to standard episodic REINFORCE.

---

## Answer key

<details>
<summary>Click to reveal answers (after you finish)</summary>

### A1 (6)
\(y = r + \gamma (1-d)\max_{a'} Q_{\theta^-}(s',a')\),  
\(L(\theta) = \mathbb{E}\big[\big(y - Q_\theta(s,a)\big)^2\big]\) (stop-grad through \(y\)).

### A2 (6)
\(\nabla_\theta J(\theta) = \mathbb{E}_\tau\Big[\sum_t G_t \nabla_\theta \log \pi_\theta(a_t|s_t)\Big]\)  
(or full-trajectory form \(G(\tau)\sum_t \nabla\log\pi\); either accepted if consistent).

### A3 (6)
\(A^\pi(s,a) = q^\pi(s,a) - v^\pi(s)\).  
A baseline \(b(s)\) does not bias the gradient because \(\mathbb{E}_{a\sim\pi}[\nabla\log\pi(a|s)\,b(s)] = 0\).

### B1 (5)
Function approximation + bootstrapping + off-policy learning.  
Replay (decorrelate / reuse) and target network (stabilize bootstrap targets) are the usual DQN mitigations.

### B2 (5)
Any two: decorrelate updates; improve sample efficiency via reuse; smooth the training distribution; allow mini-batch SGD.

### B3 (6)
Critic estimates \(v\) or \(q\) (or advantage); actor updates policy uphill on advantage / TD error.  
If critic is garbage, actor gets high-variance or wrong-signed updates → collapse or noisy policy.

### C1 (8)
Target net is copied **every step**, so it does not lag — defeats the purpose. Use periodic hard updates or Polyak soft updates; compute `q_next` from `target_net`, not `policy_net`.

### C2 (8)
Any two: (1) return must be computed **backward** in time (`G = r + gamma*G` while iterating \(t=T..0\)); forward zip produces wrong \(G_t\); (2) mixing running \(G\) forward double-counts discounts incorrectly; (3) often should use \(G_t\) from that timestep only with returns-to-go precomputed; (4) missing `.detach()` concerns less than the backward pass bug; (5) optimizing `loss` as sum without normalizing by \(T\) can be OK but the forward recursion is the critical bug.

**Scoring:** A18 + B16 + C16 = 50. Pass if \(\ge 40\) points (80%).

</details>

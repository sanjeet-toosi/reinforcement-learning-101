# Mock Interview Questions (30+)

Answer aloud first. Model answers are inside `<details>`.  
Course links: [modules](../modules/), [projects](../projects/), [exams](../exams/).

---

## MDPs & returns

### Q1. What is an MDP? List the components.

<details><summary>Model answer</summary>

A Markov Decision Process is typically \((S, A, P, R, \gamma)\) (sometimes with initial distribution \(\mu_0\)). Dynamics are Markov: next state/reward depends on \((s,a)\) only through \(P\), not the full history. The agent chooses actions via a policy \(\pi\) to maximize expected discounted return.

</details>

### Q2. Write the definition of the discounted return \(G_t\).

<details><summary>Model answer</summary>

\(G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}\).  
\(\gamma \in [0,1)\) trades off immediacy vs long-term reward (and ensures convergence for infinite horizons under bounded rewards).

</details>

### Q3. Episodic vs continuing tasks — why does the distinction matter for algorithms?

<details><summary>Model answer</summary>

Episodic tasks have terminal states / finite trajectories; MC methods that need complete returns fit naturally. Continuing tasks run forever; you rely on discounting, average-reward formulations, or truncated rollouts with bootstrapping. Mixing truncation with termination incorrectly is a common implementation bug.

</details>

### Q4. What does the Markov property buy you?

<details><summary>Model answer</summary>

The future is independent of the past given the present state (and action). That lets values be functions of \(s\) (or \(s,a\)) only. If observations omit relevant history, you effectively have a POMDP and may need memory / frame stacks.

</details>

### Q5. Define \(v_\pi\) and \(q_\pi\).

<details><summary>Model answer</summary>

\(v_\pi(s) = \mathbb{E}_\pi[G_t \mid S_t = s]\),  
\(q_\pi(s,a) = \mathbb{E}_\pi[G_t \mid S_t = s, A_t = a]\).  
Relation: \(v_\pi(s) = \sum_a \pi(a|s) q_\pi(s,a)\).

</details>

---

## Dynamic programming

### Q6. State the Bellman optimality equation for \(v_*\).

<details><summary>Model answer</summary>

\[
v_*(s) = \max_a \sum_{s',r} p(s',r|s,a)\bigl[r + \gamma v_*(s')\bigr].
\]

</details>

### Q7. Policy iteration vs value iteration — key difference?

<details><summary>Model answer</summary>

Policy iteration alternates full (or approximate) policy evaluation with greedy improvement. Value iteration merges them: repeated Bellman optimality backups without waiting for exact \(v_\pi\). VI is often simpler; PI can converge in fewer iterations when evaluation is cheap.

</details>

### Q8. Why is DP considered “planning” rather than “learning”?

<details><summary>Model answer</summary>

DP assumes a known model \(P,R\) (or access to full transition structure) and sweeps over states. Learning methods estimate values/policies from sampled experience without an explicit complete model.

</details>

---

## Monte Carlo & TD

### Q9. First-visit vs every-visit MC — what’s the difference?

<details><summary>Model answer</summary>

First-visit updates a state using the return from its first occurrence in an episode; every-visit updates on every occurrence. Both can converge to \(v_\pi\) under standard assumptions; first-visit is the classic textbook estimator with cleaner unbiasedness stories for \(v_\pi\).

</details>

### Q10. Give one advantage of TD over MC and one disadvantage.

<details><summary>Model answer</summary>

Advantage: TD bootstraps — can learn from incomplete episodes / online steps; often lower variance.  
Disadvantage: TD is biased (bootstrap) and can be unstable with FA + off-policy (deadly triad); MC is unbiased for true returns (high variance).

</details>

### Q11. SARSA vs Q-learning in one crisp contrast.

<details><summary>Model answer</summary>

SARSA: on-policy, target uses the **next action actually taken** \(Q(S',A')\).  
Q-learning: off-policy, target uses \(\max_{a'} Q(S',a')\), learning \(q_*\) while behaving with exploration.

</details>

### Q12. What is Expected SARSA?

<details><summary>Model answer</summary>

TD control where the bootstrap is \(\sum_a \pi(a|S') Q(S',a)\) instead of a sampled next action (SARSA) or a max (Q-learning). Lower variance than SARSA; with greedy \(\pi\) it becomes Q-learning-like.

</details>

### Q13. Why do we need exploration in control?

<details><summary>Model answer</summary>

Without exploring suboptimal actions, \(Q\) never gets evidence to improve; greedy-only learning can lock onto a suboptimal policy. ε-greedy, soft-max, optimistic init, UCB-style bonuses are common fixes.

</details>

---

## Function approximation & DQN

### Q14. What is the deadly triad?

<details><summary>Model answer</summary>

Instability risk from combining **function approximation**, **bootstrapping**, and **off-policy** learning. DQN mitigates with replay (decorrelate / stabilize data) and target networks (lagged bootstrap targets), among other tricks.

</details>

### Q15. Write the DQN target and explain the target network.

<details><summary>Model answer</summary>

\(y = r + \gamma (1-d)\max_{a'} Q_{\theta^-}(s',a')\).  
\(\theta^-\) is a slow/periodic copy of \(\theta\) so the regression target does not move every gradient step, reducing feedback chases.

</details>

### Q16. Why experience replay?

<details><summary>Model answer</summary>

Breaks temporal correlations in online streams, enables mini-batch SGD, and reuses rare transitions — improving stability and sample efficiency versus learning only from the latest transition.

</details>

### Q17. CartPole is “solved” — what does that usually mean?

<details><summary>Model answer</summary>

Gymnasium CartPole-v1 is commonly considered solved at an average return of **≥ 475 over 100 consecutive episodes**. Always state your eval protocol (greedy policy, seeds).

</details>

### Q18. Double DQN — what bias does it address?

<details><summary>Model answer</summary>

Max operator over noisy \(Q\) estimates causes **overestimation bias**. Double DQN decouples action selection (online net) from evaluation (target net):  
\(y = r + \gamma Q_{\theta^-}(s', \arg\max_{a'} Q_\theta(s',a'))\).

</details>

---

## Policy gradients & Actor–Critic

### Q19. State the REINFORCE gradient update idea.

<details><summary>Model answer</summary>

Sample a trajectory (or use returns-to-go); ascend  
\(\sum_t G_t \nabla_\theta \log \pi_\theta(a_t|s_t)\)  
(likelihood-ratio / score-function estimator). High variance; baselines help.

</details>

### Q20. Why does a baseline not bias the policy gradient?

<details><summary>Model answer</summary>

For any state-dependent \(b(s)\), \(\sum_a \nabla\pi(a|s) b(s) = b(s)\nabla\sum_a \pi(a|s) = 0\). So subtracting \(b(s)\) (e.g. \(V(s)\)) leaves an unbiased gradient estimator with lower variance if \(b\) is good.

</details>

### Q21. What is an advantage function and why use it?

<details><summary>Model answer</summary>

\(A(s,a) = Q(s,a) - V(s)\) measures how much better action \(a\) is than average under \(\pi\). Using \(A\) (or estimates) centers learning signals and typically reduces variance vs raw returns.

</details>

### Q22. Actor–Critic vs REINFORCE — practical difference?

<details><summary>Model answer</summary>

Actor–Critic replaces MC returns with a learned critic (bootstrapped values / TD), enabling online updates and lower variance at the cost of bias and an extra network to train. REINFORCE waits for returns (or uses full-episode \(G_t\)).

</details>

### Q23. What does an entropy bonus do in PG methods?

<details><summary>Model answer</summary>

Adds \(\mathbb{E}[H(\pi(\cdot|s))]\) to the objective to keep the policy from collapsing to a deterministic peak too early — encourages exploration. Too large → chronically random behavior.

</details>

---

## PPO

### Q24. Write the PPO probability ratio \(r_t(\theta)\).

<details><summary>Model answer</summary>

\(r_t(\theta) = \pi_\theta(a_t|s_t) / \pi_{\theta_{\text{old}}}(a_t|s_t)\). Implemented via \(\exp(\log\pi_\theta - \log\pi_{\text{old}})\); you must **store** old log-probs from rollout time.

</details>

### Q25. Explain clipping in \(L^{CLIP}\) intuitively.

<details><summary>Model answer</summary>

The objective takes a pessimistic bound when the probability ratio leaves \([1-\epsilon,1+\epsilon]\), removing incentive for huge policy updates on the current batch — a practical trust-region surrogate (vs TRPO’s hard KL constraint).

</details>

### Q26. What is GAE(\(\lambda\))?

<details><summary>Model answer</summary>

Generalized Advantage Estimation: exponentially weighted average of n-step advantage estimators via TD residuals \(\delta_t\), controlled by \(\lambda\). \(\lambda\to0\) → low variance / more bias; \(\lambda\to1\) → MC-like / higher variance.

</details>

### Q27. Name three PPO hyperparameters you’d set deliberately on Pendulum.

<details><summary>Model answer</summary>

Examples: clip \(\epsilon\) (e.g. 0.1–0.2), GAE \(\lambda\), \(\gamma\), rollout horizon / steps per update, number of epochs, minibatch size, learning rate, `vf_coef`, `ent_coef`, grad clip. Bonus: explain one tradeoff (e.g. more epochs → better fit but risk overfitting / large KL).

</details>

### Q28. Why is HalfCheetah optional in this course’s PPO project?

<details><summary>Model answer</summary>

Core path uses **Pendulum-v1** (Gymnasium, no MuJoCo). HalfCheetah-scale locomotion needs extra deps and much more compute; it’s a stretch goal after Pendulum verifies PPO math.

</details>

---

## Debugging & systems

### Q29. Returns stuck near minimum on CartPole — first five checks?

<details><summary>Model answer</summary>

(1) Reward / done flags and terminal masking in TD target; (2) action space wiring; (3) ε not stuck at 1.0 or 0.0 incorrectly; (4) learning rate / exploding loss; (5) target net never updating **or** updating every step; (6) obs dtype/device bugs; (7) replay not sampling diverse data yet.

</details>

### Q30. PPO ratio always ≈ 1.0 — what’s the bug?

<details><summary>Model answer</summary>

Usually `old_log_prob` was not stored; both terms come from the current policy (e.g. `exp(logp - logp.detach())`). Fix: cache log-probs under \(\theta_{\text{old}}\) at collection.

</details>

### Q31. Training looks great, eval is terrible — causes?

<details><summary>Model answer</summary>

Eval still exploring; train metrics smoothed misleadingly; different preprocessing; overfitting to a lucky seed; reporting training episodic return with stochastic policy while eval needs mean/deterministic actions (or vice versa). Always freeze a protocol.

</details>

### Q32. Truncated vs terminated in Gymnasium — why care for GAE/bootstrap?

<details><summary>Model answer</summary>

`terminated`: MDP ended → bootstrap value 0.  
`truncated`: time limit / artificial stop → state still has value → bootstrap with \(V(s_T)\). Using 0 on truncations biases learning on fixed-horizon envs (Pendulum, etc.).

</details>

### Q33. How would you unit-test a Gridworld before RL?

<details><summary>Model answer</summary>

Check transition probabilities sum to 1; terminals self-loop or absorb with 0 reward as designed; `reset` distribution; invariance of DP \(P\) vs `step` samples; reward signs; action semantics (UP/DOWN). Compare DP \(v_*\) against a tiny known MDP fixture.

</details>

### Q34. Off-policy data into an on-policy PPO update — what’s wrong?

<details><summary>Model answer</summary>

PPO’s surrogate assumes samples from \(\pi_{\theta_{\text{old}}}\). Reusing old rollouts across many policy versions without correction invalidates the ratio interpretation and can diverge. Use fresh rollouts (or importance-correction methods designed for it).

</details>

### Q35. Sketch how you’d explain your Project 02/03 to an interviewer in 90 seconds.

<details><summary>Model answer</summary>

Structure: (1) env + success metric; (2) algorithm equation in one line; (3) two stabilizers you implemented; (4) one plot result with a number; (5) one bug you hit and the fix. Example: “CartPole DQN, solve ≥475/100, MSE TD loss with replay + target net, hit ~500 eval, bug was bootstrapping through done.”

</details>

---

## Stretch (bonus)

### Q36. Soft Actor-Critic in one sentence vs PPO?

<details><summary>Model answer</summary>

SAC is off-policy max-entropy actor–critic with a stochastic actor and usually twin critics; PPO is on-policy clipped policy-gradient. SAC reuses replay efficiently; PPO is simpler to reason about for many control tasks but more sample-hungry.

</details>

### Q37. When would you prefer model-based RL / planning?

<details><summary>Model answer</summary>

When a decent model is cheap to learn or known, data is expensive, and planning can reduce environment samples (Dyna-style, MPC). Models can be wrong → compounding error; tabular Dyna is the course’s conceptual gateway ([Module 05](../modules/05-planning-and-model-based/)).

</details>

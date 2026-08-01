# Lesson 5 — Expected SARSA & Bias–Variance

← [Q-learning](./04_q_learning.md) · [Hub](../theory.md)

---

## Learning objectives

- Write the Expected SARSA target \(\mathbb{E}_{a\sim\pi}[Q(S',a)]\)
- Place Expected SARSA between SARSA and Q-learning
- Reason about bias / variance across MC, TD, SARSA, Q-learning
- Predict qualitative CliffWalking outcomes before coding

---

## Expected SARSA

Instead of sampling \(A'\) (SARSA) or taking \(\max\) (Q-learning), take the **expectation under \(\pi\)**:

\[
Q(S,A) \leftarrow Q(S,A) + \alpha \Big[ R + \gamma \sum_{a'} \pi(a'\mid S')\, Q(S',a') - Q(S,A) \Big]
\]

- Still **on-policy** if \(\pi\) is the behavior policy.
- Lower variance than SARSA (no sampling noise in \(A'\)).
- If \(\pi\) is greedy, Expected SARSA **equals** Q-learning.

```text
SARSA:           target uses one sample A' ~ π
Expected SARSA:  target uses Σ_a π(a|S') Q(S',a)
Q-learning:      target uses max_a Q(S',a)  (= Expected SARSA with greedy π)
```

```mermaid
flowchart TB
  MC["MC control"] --> TD["TD control family"]
  TD --> SARSA["SARSA (sample A')"]
  TD --> ES["Expected SARSA (E_π Q)"]
  TD --> QL["Q-learning (max)"]
  ES -->|"π → greedy"| QL
```

---

## Bias–variance cheat sheet

| Estimator | Bias (typical) | Variance | Notes |
|-----------|----------------|----------|-------|
| MC return | Low (unbiased for \(v_\pi\)) | High | Needs full episode |
| TD(0) | Bootstrap bias | Lower | Online |
| n-step | Tunable | Tunable | Spectrum |
| SARSA | On-policy TD bias | Sample \(A'\) noise | Safe under exploration |
| Expected SARSA | On-policy TD bias | Less than SARSA | Often strong default |
| Q-learning | Off-policy / max bias | No \(A'\) noise; max noise | Aggressive / optimistic |

**Bias** here is informal “does the target equal the true desired quantity in expectation under current estimates?” — not a single theorem for every variant. Use the table as debugging intuition.

---

## CliffWalking prediction (commit this)

Gymnasium `CliffWalking-v0`: start → goal, cliff cells give large negative reward and teleport to start.

| Agent | Typical learned path (ε>0 during training) |
|-------|--------------------------------------------|
| SARSA / Expected SARSA | Inland / safer |
| Q-learning | Along cliff edge (optimal length if no slips) |

During **evaluation** with greedy actions, Q-learning’s path is short; SARSA’s is safer but longer. Plot episodic return during **training** (with exploration): Q-learning often has worse average return because it falls in more while learning.

---

## Unified TD error view

All these methods are:

\[
\theta \leftarrow \theta + \alpha\,\delta\,\nabla_\theta \hat{q} \quad\text{(tabular: just the table entry)}
\]

with different \(\delta\):

\[
\delta^{\text{SARSA}} = R + \gamma Q(S',A') - Q(S,A)
\]
\[
\delta^{\text{ExpSARSA}} = R + \gamma \mathbb{E}_\pi[Q(S',\cdot)] - Q(S,A)
\]
\[
\delta^{\text{QL}} = R + \gamma \max_{a'} Q(S',a') - Q(S,A)
\]

---

## Where this shows up in code

```python
# Expected SARSA target for ε-greedy π
q_next = Q[s_next]  # shape (n_actions,)
greedy = np.argmax(q_next)
policy_probs = np.ones(n_actions) * (epsilon / n_actions)
policy_probs[greedy] += 1.0 - epsilon
exp_q = float(policy_probs @ q_next)
target = r + gamma * exp_q * (0.0 if terminated else 1.0)
```

Mini-project: [`../mini_project/README.md`](../mini_project/README.md).

---

## Failure modes (module-wide)

| Bug | What you see |
|-----|----------------|
| Swap SARSA / Q targets | Cliff paths “wrong way” vs textbook |
| Reward scaling ignored | \(\alpha\) that worked elsewhere fails |
| \(\gamma\) too high + long episodes | Slow, huge \(Q\) magnitudes |
| No exploration | Flat \(Q\), random walks forever |
| Evaluating with ε>0 when comparing optimality | Unfair / noisy comparison |

---

## Check yourself

1. Write the Expected SARSA target.
2. When does Expected SARSA reduce to Q-learning?
3. Why is Expected SARSA lower variance than SARSA?
4. In CliffWalking training curves, which algorithm often shows more negative spikes early?

<details>
<summary>Answers</summary>

1. \(R + \gamma \sum_{a'} \pi(a'\mid S') Q(S',a')\).  
2. When \(\pi\) is greedy w.r.t. \(Q\).  
3. It averages over actions instead of sampling one \(A'\).  
4. Q-learning — it values the cliff edge and falls in more while exploring.

</details>

---

## Module wrap

You now own the TD family that Module 05 (Dyna) will wrap with a model, Module 06 will approximate with features, and Module 07 will deep-ify into DQN.

**Practice:** [lab](../labs/lab_01_td0.py) → [SARSA](../homework/sarsa.py) → [Q-learning](../homework/q_learning.py) → [mini-project](../mini_project/README.md) → [quiz](../quizzes/quiz.md)

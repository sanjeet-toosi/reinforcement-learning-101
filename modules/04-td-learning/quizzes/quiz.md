# Quiz — Module 04: TD Learning

Answer without notes when possible. Sketch updates in LaTeX or plain text.

1. Write the TD(0) prediction update for \(V(S_t)\).
2. What does it mean that TD **bootstraps**?
3. Name one advantage of TD over Monte Carlo for long episodes.
4. Expand SARSA and write its update.
5. Is SARSA on-policy or off-policy? One sentence why.
6. Write the Q-learning TD target.
7. Why can Q-learning learn \(q_*\) while acting ε-greedy?
8. When does Expected SARSA become identical to Q-learning?
9. On CliffWalking with \(\varepsilon>0\), which method typically prefers the safer inland path — SARSA or Q-learning?
10. `terminated=True` vs `truncated=True`: which one should zero the bootstrap term?

<details>
<summary>Answers</summary>

1. \(V(S_t)\leftarrow V(S_t)+\alpha[R_{t+1}+\gamma V(S_{t+1})-V(S_t)]\) (terminal \(V=0\)).  
2. The target uses the current value estimate at \(S_{t+1}\), not only sampled rewards.  
3. Online updates every step; no need to wait for episode end.  
4. State–Action–Reward–State–Action; \(Q(S,A)\leftarrow Q(S,A)+\alpha[R+\gamma Q(S',A')-Q(S,A)]\).  
5. On-policy — \(Q\) estimates the behavior policy that generates \(A'\).  
6. \(R_{t+1}+\gamma\max_a Q(S_{t+1},a)\).  
7. Behavior explores; the backup targets the greedy (optimal) continuation — off-policy.  
8. When \(\pi\) is greedy w.r.t. \(Q\).  
9. SARSA.  
10. Zero bootstrap on `terminated`; still bootstrap on `truncated`.

</details>

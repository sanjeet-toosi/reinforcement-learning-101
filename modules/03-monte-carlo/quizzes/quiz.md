# Quiz — Module 03

Answer without looking anything up.

1. What does Monte Carlo prediction average to estimate \(v_\pi(s)\)?
2. What is the difference between first-visit and every-visit MC?
3. Why can a backward `seen` set accidentally implement last-visit?
4. What problem do exploring starts address in MC control?
5. Write the action probabilities for an ε-greedy policy.
6. In off-policy MC, what is the per-step factor inside the importance-sampling ratio \(\rho_{t:T-1}\)?

<details>
<summary>Answers</summary>

1. Observed returns \(G_t\) following visits to \(s\) under \(\pi\).  
2. FV uses only the first occurrence of \(s\) (or \((s,a)\)) per episode; EV uses every occurrence.  
3. Scanning time backward, the first encounter of \(s\) is its last chronological visit.  
4. Ensuring all state-action pairs continue to be tried so greedy policies do not starve unexplored actions.  
5. \(1-\varepsilon+\varepsilon/|\mathcal{A}|\) on a greedy action; \(\varepsilon/|\mathcal{A}|\) on each non-greedy action.  
6. \(\pi(A_k\mid S_k)/b(A_k\mid S_k)\).

</details>

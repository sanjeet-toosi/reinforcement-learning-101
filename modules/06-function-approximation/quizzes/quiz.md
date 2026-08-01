# Quiz — Module 06: Function Approximation

1. Why can’t we store a tabular \(Q\) for raw Atari frames?
2. Write the linear FA form \(\hat{q}(s,a,w)\).
3. What is \(\nabla_w \hat{q}\) for linear FA?
4. Write the semi-gradient update for \(w\) given TD error \(\delta\).
5. What does “semi-gradient” mean — what do we *not* differentiate through?
6. In one sentence, what does tile coding produce?
7. List the three ingredients of the deadly triad.
8. Why is tabular Q-learning not an example of the full deadly triad?
9. Name two benefits of experience replay.
10. Does replay make learning on-policy? Yes/No + reason.

<details>
<summary>Answers</summary>

1. Enormous / effectively continuous state space — impossible table size.  
2. \(w^\top x(s,a)\).  
3. \(x(s,a)\).  
4. \(w\leftarrow w+\alpha\delta\,x(S,A)\).  
5. The bootstrap TD target \(U\) (treat as constant).  
6. A sparse multi-hot feature vector from overlapping grids.  
7. Function approximation, bootstrapping, off-policy learning.  
8. No function approximation (each \((s,a)\) isolated).  
9. Decorrelate updates; reuse experience.  
10. No — data from past behavior policies.

</details>

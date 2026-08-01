# Quiz — Module 07: DQN

1. DQN is Q-learning plus which two classic stabilizers?
2. Write the DQN target \(y\) using \(Q_{\theta^-}\) and done flag \(d\).
3. Why keep a target network instead of bootstrapping from \(Q_\theta\) every step?
4. Should time-limit **truncation** set \(d=1\) in the bootstrap mask? Why/why not?
5. What does `gather` select in the online network forward pass?
6. Why wrap target computation in `torch.no_grad()`?
7. Name one failure mode if \(\theta^-\) is **never** updated.
8. Name one failure mode of **reward scaling** / learning-rate mismatch.
9. Is DQN on-policy or off-policy?
10. What should you plot to judge progress besides TD loss?

<details>
<summary>Answers</summary>

1. Experience replay; target network.  
2. \(y=r+\gamma(1-d)\max_{a'}Q_{\theta^-}(s',a')\).  
3. Stabilize moving TD targets / reduce harmful feedback from bootstrapping with FA.  
4. No — truncation is not MDP termination; still bootstrap with \(V\)/\(Q(s')\).  
5. \(Q_\theta(s,a)\) for the taken action \(a\).  
6. Prevent gradients into \(\theta^-\); treat \(y\) as a constant.  
7. Targets stay at initialization — learning stalls or is mis-scaled.  
8. Exploding/NaN losses and huge \(Q\) magnitudes.  
9. Off-policy.  
10. Episode returns (train + greedy eval); optionally ε and Q magnitudes.

</details>

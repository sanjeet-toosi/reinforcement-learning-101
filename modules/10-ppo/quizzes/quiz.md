# Quiz — Module 10: PPO

---

### 1. Trust region motivation

In one sentence, why does TRPO/PPO limit how far \(\pi_\theta\) moves from \(\pi_{\theta_{\mathrm{old}}}\)?

<details>
<summary>Answer</summary>

So that reuse of on-policy samples remains valid / gradients don’t follow an untrustworthy surrogate after large distribution shift.

</details>

---

### 2. Ratio

Define \(r_t(\theta)\). How do you compute it in log-space?

<details>
<summary>Answer</summary>

\(r_t=\pi_\theta(a_t|s_t)/\pi_{\theta_{\mathrm{old}}}(a_t|s_t)=\exp(\log\pi_\theta-\log\pi_{\mathrm{old}})\).

</details>

---

### 3. Clipped objective

Write \(L^{\mathrm{CLIP}}\). When \(\hat A>0\), what does clipping prevent?

<details>
<summary>Answer</summary>

\(L^{\mathrm{CLIP}}=\mathbb{E}[\min(r\hat A,\mathrm{clip}(r,1-\varepsilon,1+\varepsilon)\hat A)]\).  
For \(\hat A>0\), it prevents unbounded credit for \(r>1+\varepsilon\) (over-increasing π).

</details>

---

### 4. GAE

Write \(\delta_t\) and the backward GAE recursion.

<details>
<summary>Answer</summary>

\(\delta_t=r_t+\gamma V(s_{t+1})(1-d_t)-V(s_t)\).  
\(A_t=\delta_t+\gamma\lambda(1-d_t)A_{t+1}\) (scan backward).

</details>

---

### 5. Bug: old_logprob

At the first minibatch of the first epoch after rollout, what should the mean ratio be approximately? What does a large deviation suggest?

<details>
<summary>Answer</summary>

≈ 1. Large deviation suggests wrong/stale `old_logprob`, action mismatch, or evaluating a different distribution than the one that acted.

</details>

---

### 6. Bug: advantage norm / value clip

(a) Should you normalize returns the same way as advantages by default?  
(b) Is value clipping required for PPO?

<details>
<summary>Answer</summary>

(a) No — normalizing returns corrupts value targets unless carefully matched.  
(b) No — optional; policy ratio clipping is the core.

</details>

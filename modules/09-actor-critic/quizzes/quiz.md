# Quiz — Module 09: Actor–Critic

---

### 1. Critic as baseline

What does \(V_w(s)\) approximate when used as a baseline for \(\pi_\theta\)?

<details>
<summary>Answer</summary>

\(v_{\pi_\theta}(s)\), the state value under the current policy (approximately).

</details>

---

### 2. Advantage definition

Write \(A^\pi(s,a)\) in terms of \(Q^\pi\) and \(V^\pi\).

<details>
<summary>Answer</summary>

\(A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)\).

</details>

---

### 3. TD advantage

Write the one-step TD advantage \(\delta_t\) (include a termination mask idea).

<details>
<summary>Answer</summary>

\(\delta_t=r_{t+1}+\gamma V(s_{t+1})(1-d_t)-V(s_t)\) with \(d_t=1\) on terminal transitions that should not bootstrap.

</details>

---

### 4. A2C loss terms

Name the three terms commonly summed in an A2C-style loss.

<details>
<summary>Answer</summary>

Policy (advantage-weighted log-prob), value regression, entropy bonus.

</details>

---

### 5. Pitfall

Give one reason joint actor–critic training can fail even if value loss decreases.

<details>
<summary>Answer</summary>

The critic may fit a bad/changing policy while the actor still takes harmful high-variance or overconfident updates (e.g. entropy collapse).

</details>

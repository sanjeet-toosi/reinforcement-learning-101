# Quiz — Module 08: Policy Gradients

Answer without notes first. Then check `<details>`.

---

### 1. Objective

Write \(J(\theta)\) for an episodic policy \(\pi_\theta\) using an expectation over trajectories (or \(G_0\)).

<details>
<summary>Answer</summary>

\(J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}[R(\tau)]=\mathbb{E}_{\pi_\theta}[G_0]\) (episodic start-state form).

</details>

---

### 2. Likelihood ratio

Why do transition probabilities \(p(s'|s,a)\) disappear from \(\nabla_\theta\log p_\theta(\tau)\)?

<details>
<summary>Answer</summary>

They do not depend on \(\theta\); only \(\log\pi_\theta(a_t|s_t)\) terms survive.

</details>

---

### 3. REINFORCE update

Write the parameter update using \(G_t\) and \(\nabla\log\pi\).

<details>
<summary>Answer</summary>

\(\theta\leftarrow\theta+\alpha\sum_t G_t\nabla_\theta\log\pi_\theta(A_t|S_t)\) (or averaged over episodes).

</details>

---

### 4. Baseline

Does subtracting a state-dependent \(b(s)\) bias the policy gradient? Why/why not?

<details>
<summary>Answer</summary>

No (for \(b\) independent of the sampled action): \(\mathbb{E}_{a\sim\pi}[\nabla\log\pi(a|s)b(s)]=0\).

</details>

---

### 5. Entropy

In a *minimize* loss, how do you *encourage* higher entropy with coefficient \(\beta>0\)?

<details>
<summary>Answer</summary>

Subtract \(\beta\,\mathbb{E}[\mathcal{H}(\pi)]\) from the loss (e.g. `loss = pg_loss - beta * entropy`).

</details>

---

### 6. Code pitfall

Why should returns / advantages be detached when forming \(-\log\pi\cdot G\)?

<details>
<summary>Answer</summary>

The score-function estimator treats \(G\) (or \(\hat A\)) as a constant multiplier; differentiating through the return path is incorrect for this estimator.

</details>

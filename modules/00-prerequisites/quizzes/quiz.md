# Quiz — Module 00

Answer without looking anything up. Reveal answers only after you attempt all questions.

1. If \(Q\) has shape `(n_s, n_a)`, what is the shape of \(\max_a Q(s,a)\) stored as a vector over states?
2. Write the formula for \(\mathbb{E}[X]\) for a discrete random variable with pmf \(p(x)\).
3. Why do we call `optimizer.zero_grad()` before `loss.backward()` in a standard training step?
4. State the Markov property for a process \(S_t\).
5. In a row-stochastic transition matrix \(P\), what does row \(s\) represent?
6. Why can you not backpropagate through `action = categorical.sample()` into the logits *through the integer action*, and what quantity still depends on \(\theta\)?

<details>
<summary>Answers</summary>

1. `(n_s,)` — one max over actions per state.  
2. \(\mathbb{E}[X] = \sum_x x\, p(x)\).  
3. Gradients accumulate in `.grad` by default; without zeroing, updates use stale summed gradients.  
4. \(\Pr(S_{t+1}|S_t,\ldots,S_0)=\Pr(S_{t+1}|S_t)\) — future independent of past given present.  
5. The probability distribution over next states \(s'\) from state \(s\).  
6. Discrete sampling is nondifferentiable w.r.t. the sampled index; \(\log\pi_\theta(a|s)\) still depends on \(\theta\) and is used in score-function estimators.

</details>

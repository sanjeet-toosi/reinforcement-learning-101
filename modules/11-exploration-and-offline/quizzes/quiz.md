# Quiz — Module 11: Exploration & Offline RL

---

### 1. Exploration menu

Name three distinct exploration mechanisms and whether each fits discrete, continuous, or both.

<details>
<summary>Answer</summary>

Examples: ε-greedy (discrete), Boltzmann (discrete), Gaussian/entropy on \(\sigma\) (continuous), entropy bonus (both), intrinsic bonuses (both).

</details>

---

### 2. Optimism

State the optimism-in-the-face-of-uncertainty idea in one sentence.

<details>
<summary>Answer</summary>

Prefer actions that look good *or* are uncertain (bonus shrinks with experience) so under-tried options get pulled.

</details>

---

### 3. Off-policy vs offline

What is the difference between off-policy learning and offline RL?

<details>
<summary>Answer</summary>

Off-policy: learn about \(\pi\) from data of \(\mu\), but you may still interact with the env.  
Offline: dataset is fixed — no further interaction for learning.

</details>

---

### 4. Shift failure

Why can naive Q-learning on a fixed dataset produce a catastrophic policy?

<details>
<summary>Answer</summary>

OOD actions have unconstrained \(Q\); bootstrapping overestimates them; greedy \(\pi\) leaves data support and fails.

</details>

---

### 5. Conservatism

What is the intuitive goal of a CQL-style penalty?

<details>
<summary>Answer</summary>

Push down Q-values on actions the policy prefers that are unsupported / overestimated relative to data actions.

</details>

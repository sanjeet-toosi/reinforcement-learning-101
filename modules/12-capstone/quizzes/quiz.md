# Quiz — Module 12: Capstone Design / Defense

These are **defense** questions. Answer for *your* project. Sample rubric notes are in `<details>` — your answers should be project-specific.

---

### 1. Env–algorithm fit

Why is your algorithm appropriate for this action space and horizon? What would you pick instead if the action space flipped (discrete ↔ continuous)?

<details>
<summary>Rubric</summary>

Strong answers cite action type, sample efficiency, and at least one alternative with a tradeoff (e.g. DQN vs PPO).

</details>

---

### 2. Success metric

State your success metric. How could someone game it unfairly, and how does your protocol prevent that?

<details>
<summary>Rubric</summary>

Mentions eval length, seeds, selection rule fixed in advance, no cherry-picking.

</details>

---

### 3. Ablation

What single factor did you ablate? What hypothesis did it test? What did the curves show?

<details>
<summary>Rubric</summary>

One factor, clear hypothesis, evidence-linked conclusion (even if negative result).

</details>

---

### 4. Failure mode

Describe a real bug or failure you hit (NaNs, collapse, shift, reward scaling). How did you diagnose it?

<details>
<summary>Rubric</summary>

Specific logs/signals (entropy, KL, grad norms, Q scale) — not “I tuned LR randomly forever.”

</details>

---

### 5. Inference

List everything required to reproduce a demo from a cold machine (files + commands). What breaks if obs normalization is omitted?

<details>
<summary>Rubric</summary>

ckpt + config + deps + run command; normalization mismatch called out if used.

</details>

---

### 6. Ethics / safety lite

If this policy controlled a real system, what distributional shift would scare you (offline or sim-to-real)? What constraint would you add?

<details>
<summary>Rubric</summary>

Names a shift (new states, human presence, actuator wear) and a concrete constraint (action limits, conservative policy, human veto).

</details>

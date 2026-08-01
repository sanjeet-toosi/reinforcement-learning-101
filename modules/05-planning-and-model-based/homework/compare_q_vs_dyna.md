# Homework — Compare Q-learning vs Dyna-Q (Written)

**Type:** Written analysis (with optional plots from [`../labs/lab_01_dyna_q.py`](../labs/lab_01_dyna_q.py)).

**Length:** ~1–2 pages.

## Prompt

Train (or cite runs of) tabular **Q-learning** (\(n=0\)) and **Dyna-Q** (\(n>0\)) on the same small discrete environment with matched seeds and exploration.

Answer **all** of the following:

### 1. Sample efficiency

- Which agent reaches a competent policy in fewer **real environment steps**?
- Attach or describe a learning curve with **env steps** (or episodes) on the x-axis.

### 2. Compute / wall-clock

- Which agent uses more compute **per env step**?
- When would you prefer \(n=0\) even if Dyna needs fewer env steps?

### 3. Model quality

- What does your tabular model store?
- Describe one scenario where planning on a **wrong** model would hurt performance.

### 4. Conceptual check

- In 3–5 sentences: explain Dyna as “real update + model update + \(n\) imagined Q-learning backups.”
- Why does sampling only previously observed \((s,a)\) matter?

## Deliverable

Submit `compare_q_vs_dyna_ANSWER.md` (or PDF) in this `homework/` folder with clear headings matching §1–4.

## Rubric (pass bar)

| Criterion | Pass |
|-----------|------|
| Separates sample efficiency vs wall-clock | Yes |
| Correct Dyna loop description | Yes |
| Model-error failure mode is plausible | Yes |
| Not just “Dyna is always better” | Yes |

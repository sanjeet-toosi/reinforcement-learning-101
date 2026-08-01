# Theory Hub — Module 05: Planning & Model-Based

This hub is your **table of contents**. Read the lessons in order.

**Self-teach rule:** After each lesson, answer the “Check yourself” questions without scrolling up. You should be able to draw the Dyna architecture and explain what the model stores.

---

## Mental model for the whole module

```text
Model-free:  experience → update Q/V directly
Model-based: experience → update MODEL
             model + Q   → simulated experience → more Q updates (planning)

Dyna = do both every real step: one real update + n imagined updates
```

Planning is **not** “thinking with a neural net.” It is **using a transition/reward model to generate backups** without querying the real environment.

---

## Architecture overview

```mermaid
flowchart TB
  ENV["Real env"] -->|s,a,r,s'| MF["Direct RL update on Q"]
  ENV -->|s,a,r,s'| MOD["Update model Model(s,a)→(r,s')"]
  MOD --> SIM["Sample (ŝ,â) from remembered pairs"]
  SIM --> PLAN["Simulated Q-learning backup"]
  PLAN --> Q["Q-table"]
  MF --> Q
```

---

## Lesson map

| # | Lesson | What you will own | Time |
|---|--------|-------------------|------|
| 1 | [Model-based intuition](./theory/01_model_based_intuition.md) | What a model is; planning vs learning | 35–45 min |
| 2 | [Dyna architecture](./theory/02_dyna_architecture.md) | Full Dyna-Q; \(n\) planning steps | 45–60 min |
| 3 | [When models help](./theory/03_when_models_help.md) | Sample efficiency, model error, compute | 35–45 min |

---

## Master idea (commit this)

After each real transition \((S,A,R,S')\):

1. **Direct RL:** Q-learning (or SARSA) update on \((S,A,R,S')\)
2. **Model learning:** store / update \(\widehat{P},\widehat{R}\) (tabular: remember \(R,S'\) for \((S,A)\))
3. **Planning:** repeat \(n\) times — sample a past \((s,a)\), query model for \((r,s')\), apply the same Q update

\[
n = 0 \Rightarrow \text{ordinary Q-learning}
\]

---

## Done when

- You can implement [`labs/lab_01_dyna_q.py`](./labs/lab_01_dyna_q.py)
- You can explain: model, planning step, why Dyna can need fewer **env** interactions
- [Homework](./homework/compare_q_vs_dyna.md) is written clearly
- [Quiz](./quizzes/quiz.md) feels like review

**Next module:** [06 — Function Approximation](../06-function-approximation/theory.md)

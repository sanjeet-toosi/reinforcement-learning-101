# Module 06 — Function Approximation

**Goal:** Move beyond tables — approximate \(v\) / \(q\) with parameterized functions (focus: **linear** FA), understand features / tile coding, and respect the **deadly triad**.

**Outcomes**
- Explain why tabular methods fail on large / continuous spaces
- Derive linear TD / semi-gradient Q-learning updates
- Sketch tile coding / feature maps
- State the deadly triad and why experience replay helps (motivation for DQN)
- Implement a minimal linear FA control stub

**Estimated time:** 7–10 hours

## File map

| Path | Purpose |
|------|---------|
| [theory.md](./theory.md) | **Theory hub** (TOC / navigator) |
| [theory/01_why_function_approx.md](./theory/01_why_function_approx.md) | Curse of dimensionality; generalization |
| [theory/02_linear_fa.md](./theory/02_linear_fa.md) | \(\hat{q}(s,a,w)=w^\top x(s,a)\); semi-gradient TD |
| [theory/03_features_and_tile_coding.md](./theory/03_features_and_tile_coding.md) | Features, tiles, hashing intuition |
| [theory/04_deadly_triad.md](./theory/04_deadly_triad.md) | Off-policy + bootstrap + FA |
| [theory/05_experience_replay_motivation.md](./theory/05_experience_replay_motivation.md) | Correlation / reuse → replay |
| [labs/lab_01_linear_fa.py](./labs/lab_01_linear_fa.py) | Linear FA Q-learning stub |
| [homework/tile_coding_sketch.py](./homework/tile_coding_sketch.py) | Feature / tile-coding sketch |
| [quizzes/quiz.md](./quizzes/quiz.md) | Self-check |

**Start theory here:** [theory.md](./theory.md) → Lesson 1: [Why function approx](./theory/01_why_function_approx.md)

## Pass criteria
- You can write the linear semi-gradient TD update from memory
- Lab runs on a small continuous or featurized env (CartPole with crude features OK)
- You can name all three deadly-triad ingredients
- Quiz distinguishes tabular stability from FA instability

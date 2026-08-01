# Lesson 1 — Why Function Approximation

← [Theory hub](../theory.md) · Next → [Linear FA](./02_linear_fa.md)

---

## Learning objectives

- Quantify why tabular \(Q(s,a)\) fails for large / continuous spaces
- Explain **generalization**: updating one state affects similar states
- State the shift from “store a number” to “fit a function”
- Preview linear vs nonlinear approximators

---

## Real-world examples

### 1. Map of every GPS coordinate

Storing a value for every latitude/longitude/speed is impossible. Weather apps **fit a model** over space — same idea as \(\hat{v}(s,w)\).

### 2. Recognizing faces

You do not memorize every pixel array. You learn features that generalize to new photos. FA in RL learns features (or uses hand-crafted ones) so new states inherit knowledge.

### 3. CartPole angles

Continuous angle \(\theta \in \mathbb{R}\) → infinitely many states. Tabular discretization is crude; a function \(\hat{q}(\theta,\dot\theta,\ldots)\) is natural.

---

## Mental model

```text
Tabular:   Q is a giant spreadsheet. Empty cells know nothing.
FA:        Q̂ is a formula. Nearby inputs → related outputs.
```

```mermaid
flowchart TB
  subgraph tab["Tabular"]
    S1["s1"] --> Q1["Q[s1]"]
    S2["s2"] --> Q2["Q[s2]"]
  end
  subgraph fa["Function approx"]
    S["s"] --> X["features / net"]
    X --> QH["Q̂(s,a,w)"]
    W["shared w"] --> QH
  end
```

---

## The scale problem

| Setting | \(|\mathcal{S}|\) (order) | Tabular feasible? |
|---------|---------------------------|-------------------|
| 5×5 grid | \(10^1\)–\(10^2\) | Yes |
| Chess (rough) | astronomical | No |
| Atari raw pixels | \(256^{210\times160}\) absurd | No |
| CartPole continuous | uncountable | Only via discretization / FA |

Even “moderate” MDPs explode with **factored state** (curse of dimensionality): \(k\) binary factors → \(2^k\) states.

---

## Generalization: blessing and curse

**Blessing:** Visit \((s,a)\), improve estimates for similar \(s'\).  
**Curse:** A wrong update can **corrupt** a whole region of state space. Tabular methods isolate errors to one cell.

```text
Update at s=3.14 rad
  → tabular: only bin 3.14 moves
  → FA: all states with similar features move a bit
```

---

## Approximation objective (intuition)

We want \(\hat{q}(\cdot,\cdot,w) \approx q_\pi\) or \(q_*\), measured under the state distribution the agent visits. Unlike supervised learning, **targets move** (bootstrap) and **data distribution depends on \(w\)** (policy depends on \(Q̂\)). That is why RL + FA is harder than regressing a fixed dataset.

---

## Linear vs deep (roadmap)

| Approximator | Form | Role in course |
|--------------|------|----------------|
| Linear | \(w^\top x(s,a)\) | This module — clear math |
| Tile coding / RBF features | sparse \(x(s)\) | Homework sketch |
| Neural net | \(Q_\theta(s,a)\) | Module 07 DQN |

---

## Where this shows up in code

| Idea | Location |
|------|----------|
| Feature vector + weights | [`lab_01_linear_fa.py`](../labs/lab_01_linear_fa.py) |
| Tile features | [`tile_coding_sketch.py`](../homework/tile_coding_sketch.py) |
| Deep \(Q_\theta\) | Module 07 |

---

## Failure modes

| Mistake | Result |
|---------|--------|
| Giant fine grid “discretization” | Memory blowup; still no smooth generalization |
| Assume FA is “just like tabular” | Shock when off-policy TD diverges |
| Features that ignore task-relevant coords | Agent cannot distinguish good/bad states |

---

## Check yourself

1. Give one reason tabular Q-learning fails on raw Atari pixels.
2. What is generalization in FA?
3. Why is RL FA harder than ordinary supervised regression?
4. Name the approximator form used in this module’s core math.

<details>
<summary>Answers</summary>

1. State space is astronomically large; cannot allocate a cell per image.  
2. Parameter updates change predictions for many similar states, not just one.  
3. Targets bootstrap/move; data distribution depends on the current policy / \(w\).  
4. Linear: \(\hat{q}(s,a,w)=w^\top x(s,a)\).

</details>

---

## What’s next

Lesson 2 derives the linear semi-gradient update you will code.

Next → [Linear FA](./02_linear_fa.md)

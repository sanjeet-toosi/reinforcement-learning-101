# Lesson 3 — Features & Tile Coding

← [Linear FA](./02_linear_fa.md) · [Hub](../theory.md) · Next → [Deadly triad](./04_deadly_triad.md)

---

## Learning objectives

- Separate **representation** \(x(s,a)\) from **weights** \(w\)
- Explain tile coding as overlapping coarse grids
- Sketch one-hot / multi-hot sparse features
- Know hashing as a practical compression trick

---

## Real-world example

City zoning maps overlay multiple grids (residential, flood, school districts). A house activates several overlapping zones — like a state activating several tiles. The “value” of a zone is learned (\(w_i\)); which zones fire is the feature map.

---

## What makes a good feature?

| Desideratum | Why |
|-------------|-----|
| Task-relevant | Distinguish states with different values |
| Generalizing | Similar states share active features |
| Discriminative | Dissimilar states differ in \(x\) |
| Reasonable scale | Keeps \(\alpha\) tunable |

Bad features ⇒ even perfect linear learning cannot represent \(q_*\).

---

## Building \(x(s,a)\)

Common patterns:

1. **State features + action offset:** \(x(s,a)\) is zeros except a block for action \(a\) filled with \(\phi(s)\).
2. **Separate weights per action:** \(w^{(a)\top}\phi(s)\) — equivalent to block features.
3. **Polynomial / RBF / tiles** on continuous coordinates.

```text
φ(s) ∈ R^{d_s}
x(s, a=0) = [ φ(s) , 0 , 0 ]
x(s, a=1) = [ 0 , φ(s) , 0 ]
x(s, a=2) = [ 0 , 0 , φ(s) ]
w ∈ R^{3 d_s}
```

---

## Tile coding (intuition)

Partition continuous space into grids (**tilings**). Several tilings, each shifted, produce overlapping active tiles.

```text
Tiling 0:   |  |  |  |  |  |
Tiling 1:     |  |  |  |  |   (offset)
State ● activates one tile per tiling → sparse multi-hot vector
```

\[
x_i(s) =
\begin{cases}
1 & \text{tile } i \text{ active}\\
0 & \text{otherwise}
\end{cases}
\]

Number of active features ≈ number of tilings (often 8). Generalization width ≈ tile width; resolution improves with more / finer tilings.

```mermaid
flowchart LR
  s["continuous s"] --> T0["tiling 0 → tile id"]
  s --> T1["tiling 1 → tile id"]
  s --> Tk["tiling k → tile id"]
  T0 --> x["sparse x(s)"]
  T1 --> x
  Tk --> x
```

---

## Hashing trick (practical)

Huge tile index space → hash tile ids into a fixed vector length \(d\) (collisions possible). Educational sketch: ignore hashing; production tile coding often uses it.

---

## ASCII example (1D)

Position \(p\in[0,1]\), 2 tilings, 4 tiles each:

```text
p = 0.30

Tiling A tiles: [0,.25) [.25,.5) [.5,.75) [.75,1]
                 active: index 1

Tiling B (shift .125):
                 active: index 1 (example)

x has 8 dims; two 1's set.
```

---

## Where this shows up in code

[`homework/tile_coding_sketch.py`](../homework/tile_coding_sketch.py):

```python
def tile_features(state: np.ndarray, n_tilings: int, n_tiles: int) -> np.ndarray:
    """Return a multi-hot vector with ~n_tilings active entries."""
    ...
```

Also used historically in MountainCar linear FA demos (Sutton & Barto).

---

## Failure modes

| Bug | Symptom |
|-----|---------|
| Tiles too coarse | Cannot separate good/bad regions |
| Tiles too fine + little data | No generalization; slow learning |
| Forgot action in features | Same \(\hat{q}\) for all actions |
| Dense RBF everywhere | Slow; less sparse than tiles |
| No normalization of continuous coords | One dim dominates tile indices |

---

## Check yourself

1. What does tile coding produce as \(x(s)\)?
2. Why use multiple overlapping tilings instead of one fine grid?
3. How can you encode actions with state features \(\phi(s)\)?
4. What happens if features ignore a critical state variable?

<details>
<summary>Answers</summary>

1. A sparse multi-hot vector with one active tile per tiling (approximately).  
2. Overlaps give smoother generalization; multiple offsets improve resolution without a single ultra-fine grid.  
3. Block / one-hot expand: put \(\phi(s)\) in the slot for action \(a\).  
4. \(\hat{q}\) cannot depend on that variable — approximation error floor.

</details>

---

## What’s next

The danger zone: off-policy bootstrapped FA — the deadly triad.

Next → [Deadly triad](./04_deadly_triad.md)

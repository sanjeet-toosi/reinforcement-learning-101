# Lesson 3 — Episodic vs Continuing

← [MDP tuple](./02_mdp_tuple.md) · [Hub](../theory.md) · Next → [Returns & discount](./04_returns_and_discount.md)

---

## Learning objectives

- Distinguish episodic and continuing tasks
- Model episode ends with absorbing states
- Explain `terminated` vs `truncated` in Gymnasium
- Know when \(\gamma=1\) is safe

---

## Real-world analogy

**Episodic:** a chess game — clear start, clear checkmate/draw, then reset.  
**Continuing:** climate control in a building — no “game over,” just ongoing cost/comfort forever.

---

## Definitions

### Episodic

Interaction breaks into finite **episodes**. Each episode ends in a **terminal state** \(S_T\) (random \(T\)).

\[
S_0,A_0,R_1,S_1,\ldots,S_T
\]

After termination, the agent resets (new \(S_0\)).

Examples: CartPole fall, Gridworld reach goal, Blackjack go bust.

### Continuing

No natural end. Trajectory is infinite:

\[
S_0,A_0,R_1,S_1,A_1,R_2,\ldots
\]

Examples: queueing control, some robotics locomotion benchmarks without fall termination.

---

## Absorbing terminal trick

To use one formalism for both, treat terminal \(t\) as **absorbing**:

\[
P(t|t,a)=1, \quad r(t,a)=0 \quad \forall a
\]

Then the process continues forever mathematically, but returns stop accumulating after \(T\).

```text
… → s → goal → T → T → T → …
                 r=+1  r=0  r=0
```

---

## Finite horizon vs indefinite

| Kind | Horizon | Notes |
|------|---------|-------|
| Finite fixed \(H\) | always \(H\) steps | time may need to be in the state |
| Indefinite episodic | random \(T\) | goal / failure ends |
| Infinite continuing | \(\infty\) | need \(\gamma<1\) or average-reward |

If rewards depend on “steps left,” put time in \(S_t\) or you break the Markov property.

---

## Gymnasium: `terminated` vs `truncated`

| Flag | Meaning | Bootstrap in TD? |
|------|---------|------------------|
| `terminated` | true terminal (goal/death) | **No** — \(v(s')=0\) |
| `truncated` | external limit (time cap) | **Yes** — episode cut artificially; \(v(s')\) still meaningful |

```python
done = terminated or truncated          # end the rollout loop
bootstrap = (not terminated)            # TD target uses γ v(s') if True
```

**Common bug:** treating time-limit truncation as death → systematically pessimistic values.

---

## Discount and \(\gamma=1\)

- **Continuing + \(\gamma=1\):** \(\sum_{k=0}^\infty R_{t+k+1}\) may diverge; use \(\gamma<1\) or **average reward** \(\lim_{H\to\infty}\frac{1}{H}\mathbb{E}[\sum_{t=0}^{H-1}R_{t+1}]\).
- **Episodic + \(\gamma=1\):** OK if every episode ends almost surely and total reward is well-defined (e.g. −1 per step until goal).

This course focuses on **discounted episodic** tasks first.

---

## Where this shows up in code

```text
reset() → interact until terminated or truncated → compute G_t → reset()
```

Monte Carlo (Module 03) needs complete episodes.  
Actor–critic / DQN can learn from truncated streams with correct bootstrap flags.

---

## Failure modes / common bugs

1. **No terminal transition in tabular \(P\)** — DP thinks you can leave the goal.
2. **Reset without clearing episode buffers** — contaminates returns.
3. **Comparing episodic returns of different lengths** without care — longer survival may mean higher sum or just more −1 steps.
4. **Average-reward problem solved with discounted code** — mismatched objective.
5. **Hidden time limit** in Gym wrappers you did not notice.

---

## Check yourself

1. What is an absorbing terminal state?
2. When is \(\gamma=1\) typically safe?
3. Should TD bootstrap when `truncated=True` but `terminated=False`?
4. Name one continuing task.

<details>
<summary>Answers</summary>

1. A state that transitions only to itself with reward 0 (episode has effectively ended).  
2. Episodic tasks with almost-sure finite termination and well-defined total reward.  
3. Yes — truncation is not a true terminal.  
4. Ongoing HVAC / server admission control / perpetual trading (no natural episode).

</details>

---

## What’s next

Lesson 4 defines **returns** and the role of \(\gamma\) quantitatively.

Next → [Returns & discount](./04_returns_and_discount.md)

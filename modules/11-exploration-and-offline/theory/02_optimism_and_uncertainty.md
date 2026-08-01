# Lesson 2 — Optimism & Uncertainty

← [Exploration strategies](./01_exploration_strategies.md) · [Hub](../theory.md) · Next → [Off-policy recap](./03_off_policy_recap.md)

---

## Learning objectives

- State the “optimism in the face of uncertainty” principle
- Write a UCB-style score for bandits and map the idea to MDPs
- Contrast directed exploration (bonuses) with undirected noise

---

## Principle

Prefer actions that are either **high-value** or **uncertain** (possibly high). Formally (bandit UCB1 sketch):

\[
a_t = \arg\max_a\Big(\hat\mu_a + c\sqrt{\frac{\ln t}{n_a}}\Big)
\]

The bonus \(\propto 1/\sqrt{n_a}\) shrinks as counts grow — explore unknown arms, then exploit.

```mermaid
flowchart LR
  MU["μ̂(a)"] --> SCORE["μ̂ + bonus(uncertainty)"]
  U["uncertainty(a)"] --> SCORE
  SCORE --> ARG["arg max_a"]
```

---

## In MDPs / deep RL

| Idea | Form |
|------|------|
| Count-based | Bonus \(b(s,a)\propto 1/\sqrt{n(s,a)}\) |
| Pseudo-counts / RND | Novelty from prediction error |
| Ensemble disagreement | Variance across \(Q\) heads as uncertainty |
| Upper confidence bounds on \(Q\) | Act greedily w.r.t. \(Q+\mathrm{bonus}\) |

Deep RL rarely has exact counts — proxies approximate the same spirit.

---

## Undirected vs directed

- **Undirected:** ε-greedy, isotropic Gaussian noise — may re-visit known states forever.
- **Directed:** bonuses push toward uncertain regions — better in sparse reward / large state spaces.

---

## Where this shows up in code

```python
# Toy UCB1
bonus = c * np.sqrt(np.log(t + 1) / (counts + 1e-8))
a = int(np.argmax(means + bonus))
```

Interview soundbite: “Optimism adds a bonus that shrinks with experience so the agent prioritizes under-visited actions.”

---

## Check yourself

1. Write a UCB-style action score for bandits.
2. Why does the bonus shrink with \(n_a\)?
3. Give one deep-RL proxy for uncertainty.

<details>
<summary>Answers</summary>

1. \(\hat\mu_a + c\sqrt{(\ln t)/n_a}\) (UCB1-style).  
2. More data → less uncertainty → less need to explore that arm.  
3. Ensemble variance, RND error, learned count features, etc.

</details>

---

## What’s next

Lesson 3 recaps off-policy learning — the bridge to offline RL.

Next → [Off-policy recap](./03_off_policy_recap.md)

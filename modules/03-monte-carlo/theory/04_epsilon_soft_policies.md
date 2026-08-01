# Lesson 4 — Epsilon-Soft Policies

← [MC control & ES](./03_mc_control_exploring_starts.md) · [Hub](../theory.md) · Next → [Importance sampling intro](./05_importance_sampling_intro.md)

---

## Learning objectives

- Define ε-soft and ε-greedy policies
- Run on-policy MC control without exploring starts
- See the optimality target: best among ε-soft policies
- Implement action selection and improvement stably

---

## Intuition

If the policy **always** leaves probability \(\varepsilon\) to try something random, every action keeps being tried from states you visit.  
You no longer need teleporting starts — exploration is baked into \(\pi\).

---

## Definitions

A policy is **ε-soft** if

\[
\pi(a|s) \ge \frac{\varepsilon}{|\mathcal{A}|} \quad \forall\, s,a
\]

**ε-greedy** w.r.t. \(Q\) (common instance):

\[
\pi(a|s)=
\begin{cases}
1-\varepsilon+\varepsilon/|\mathcal{A}| & a = a^\star(s)\in\arg\max_{a'} Q(s,a') \\
\varepsilon/|\mathcal{A}| & a \neq a^\star(s)
\end{cases}
\]

```text
with probability 1-ε:  pick greedy action
with probability ε:    pick uniformly at random among all actions
```

(Equivalent to the formula above.)

---

## On-policy MC control (ε-soft)

```text
Initialize Q(s,a), π ε-greedy w.r.t. Q

for each episode:
    Generate episode following π          # no special start required
    For each first-visit (s,a):
        update Q(s,a) ← average of returns
    For each s in episode:
        π(·|s) ← ε-greedy w.r.t. Q(s,·)
```

### Convergence target

On-policy ε-soft MC control converges to the **best ε-soft policy**, not necessarily the fully greedy \(\pi_*\) of the MDP.  
As \(\varepsilon \to 0\) slowly (GLIE schedules), you approach \(\pi_*\).

In practice: fixed small \(\varepsilon\) (e.g. 0.1) for learning, evaluate with \(\varepsilon=0\) greedily.

---

## Algorithm details

```python
def epsilon_greedy_action(Q_s, epsilon, rng):
    n_a = Q_s.shape[0]
    if rng.random() < epsilon:
        return int(rng.integers(n_a))
    # tie-break randomly among maximizers (recommended)
    max_q = Q_s.max()
    candidates = np.flatnonzero(Q_s == max_q)
    return int(rng.choice(candidates))


def epsilon_greedy_probs(Q_s, epsilon):
    n_a = Q_s.shape[0]
    probs = np.full(n_a, epsilon / n_a)
    a_star = np.argmax(Q_s)  # or random among ties
    probs[a_star] += 1.0 - epsilon
    return probs
```

---

## GPI picture

```mermaid
flowchart TB
  pi["ε-soft π"] --> roll[Roll out episodes]
  roll --> Q["MC estimate qπ"]
  Q --> eg["ε-greedy improve"]
  eg --> pi
```

Same GPI as ES-MC; exploration mechanism differs.

---

## Where this shows up in code

- Homework `mc_control.py` — ε-soft option for CartPole-tabular? (CartPole needs discretization) or Gridworld
- SARSA (Module 04) is the TD cousin of on-policy ε-greedy control
- DQN uses ε-greedy **behavior** with off-policy Q-learning updates

---

## Failure modes / common bugs

1. **ε=0 during training** — same trap as greedy without ES.
2. **Decaying ε to 0 too fast** — premature lock-in.
3. **Deterministic tie-break always picking action 0** — systematic bias.
4. **Evaluating training ε-policy returns** as “performance” without a greedy eval pass.
5. **Softmax vs ε-greedy confusion** — both explore; different math.
6. **Updating \(\pi\) only for states not seen** — stale policy elsewhere is OK if \(Q\) global; ensure you don't reset \(Q\).

---

## Check yourself

1. Write \(\pi(a|s)\) for ε-greedy when \(a\) is greedy vs not.
2. Does on-policy ε-soft MC converge to the MDP’s \(\pi_*\) for fixed \(\varepsilon>0\)?
3. Why does ε-soft remove the need for exploring starts?
4. How should you report final performance?

<details>
<summary>Answers</summary>

1. \(1-\varepsilon+\varepsilon/|\mathcal{A}|\) vs \(\varepsilon/|\mathcal{A}|\).  
2. No — to the optimal **ε-soft** policy; need \(\varepsilon\to0\) (GLIE) for \(\pi_*\).  
3. Every action keeps positive probability in visited states, so \(Q(s,a)\) keeps updating.  
4. Often: train with ε-soft, evaluate with greedy (\(\varepsilon=0\)) or report both.

</details>

---

## What’s next

Lesson 5 introduces **off-policy** learning via importance sampling — behave with \(b\), learn \(q_\pi\).

Next → [Importance sampling intro](./05_importance_sampling_intro.md)

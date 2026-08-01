# Project 04 — Report

Fill every section. Keep it tight (roughly 1–3 pages).

## 1. Problem

- What decision problem are you solving?
- Why is RL appropriate (vs supervised / open-loop control)?

## 2. MDP specification

| Element | Your definition |
|---------|-----------------|
| State / observation | |
| Actions | |
| Reward | |
| \(\gamma\) | |
| Termination / truncation | |
| Episode horizon (if any) | |

Markov sufficiency: does the observation contain enough history? If not, what did you add (or knowingly omit)?

## 3. Method

- Algorithm chosen and [module link](../../modules/):
- Why this algorithm fits the action space and data budget:
- Key hyperparameters:

## 4. Results

- Random baseline mean return:
- Trained agent mean return (n episodes):
- Learning curve path: `plots/...`
- Seeds:

## 5. Ablations / failure modes

- One thing you changed (reward, network size, \(\epsilon\), …) and what happened:
- Remaining failure modes:

## 6. Reproduction

```bash
# exact commands
python train_agent.py
```

## 7. Reflection

What would you do differently with 10× compute or a real deployment constraint?

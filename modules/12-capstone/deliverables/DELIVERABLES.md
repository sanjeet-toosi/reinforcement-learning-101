# Capstone deliverables — definition of done

Check every box before claiming the curriculum complete.

## Project definition

- [ ] Environment chosen (Gymnasium id or custom) — **no MuJoCo required**
- [ ] Algorithm family chosen (DQN / Actor–Critic / PPO / other) with written justification
- [ ] Success metric stated in one sentence (threshold + eval protocol)

## Implementation

- [ ] Training script runs from a clean venv via `requirements.txt`
- [ ] Config frozen (file or dataclass) and checked into the project folder
- [ ] Checkpoint saved (`ckpt.pt` or equivalent) with architecture metadata

## Experiments

- [ ] Baseline learning curve (mean return vs steps/episodes)
- [ ] ≥1 ablation changing a **single** factor; compared on the same seeds when possible
- [ ] ≥3 seeds **or** explicit limitation note if compute-bound (with at least 1 full seed + sensitivity check)

## Evaluation & shipping

- [ ] Eval protocol documented (N episodes, deterministic/stochastic policy, seeds)
- [ ] Final numbers: mean ± std (or median/IQR) under that protocol
- [ ] Inference script loads checkpoint and rolls out **without** retraining
- [ ] Optional: gif / short video of a successful episode

## Write-up / defense

- [ ] 1–2 page report: goal, method, results, ablation, failures, next steps
- [ ] Answers to [`../quizzes/quiz.md`](../quizzes/quiz.md) for *your* project
- [ ] Honest section: what you would do with 10× compute

## Related path

End-goal project folder: [`../../../projects/04-custom-env-agent/`](../../../projects/04-custom-env-agent/)

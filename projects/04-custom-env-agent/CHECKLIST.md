# Project 04 — Checklist

Related: [Module 12 — Capstone](../../modules/12-capstone/), [Module 01 — MDPs](../../modules/01-mdps-and-returns/).

## Environment design

- [ ] Problem stated in plain language (what is success?)
- [ ] MDP elements listed: \(S, A, P\) (or sim), \(R, \gamma\), terminals
- [ ] `observation_space` / `action_space` correct types and bounds
- [ ] `reset` returns `(obs, info)`; `step` returns `(obs, reward, terminated, truncated, info)`
- [ ] Episode cannot run forever without `truncated` or `terminated`
- [ ] Reward scale is sane (not \(10^6\) spikes without reason)

## Agent

- [ ] Chosen method matches discrete vs continuous actions
- [ ] Linked to curriculum module you used
- [ ] Random baseline reported for comparison
- [ ] Learning curve saved

## Report & reproducibility

- [ ] `REPORT_TEMPLATE.md` filled (or `REPORT.md` derived from it)
- [ ] Seeds, hyperparams, and wall-clock noted
- [ ] One ablation or failure case discussed
- [ ] Clear “how to run” instructions

## Oral defense

1. Is your env Markov in the observation you provide? If not, what is missing?
2. What would break if reward shaping were removed?
3. Why did you pick this algorithm over the next simplest alternative?

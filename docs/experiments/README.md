# Experiment write-ups

One file per experiment worth keeping: `YYYY-MM-DD_<short-name>.md`. Raw run directories in
`experiments/` are git-ignored; this folder is the durable record.

## Template

```markdown
# <Title>

- Date:
- Question: what we wanted to learn (one sentence)
- Hypothesis: expected outcome, written before running
- Run ids: experiments/<run_id> (one per seed)
- Config hash(es):
- Git commit: (clean tree required)
- Hardware: e.g. RTX 4060 Laptop 8 GB, driver, torch/CUDA versions
- Data: manifest names + versions
- Compute used: GPU-hours, tokens

## Results
Table of metrics with seeds; plots if any. Measured numbers only.

## Interpretation
What the result supports, what it does not, confounders.

## Decision / follow-up
Link to DECISIONS.md entry if the result changed a decision.
```

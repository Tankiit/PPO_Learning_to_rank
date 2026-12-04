# LLM judge uncertainty: starter pilot

Separate from the October explanation ranking paper. Run from repository root:
```sh
uv venv .venv-judge
source .venv-judge/bin/activate
uv pip install -r requirements-judge-uq.txt
python -m pytest tests/judge_uq -q
python -m src.judge_uq.cli --output runs/judge_uq/synthetic.jsonl
```

Implemented: Dirichlet-categorical baseline in nats, ensemble MI proxy, synthetic worlds, raw ChaosNLI vote adapter, candidate pair adapter, group-disjoint splitting.
Synthetic worlds share marginal predictive probability but differ in latent human preference. A fixed symmetric prior cannot identify the world at zero votes; posterior uncertainty is model-relative. Neither raw judge sampling nor ensemble MI identifies human AU/EU. ChaosNLI is a label-judgment benchmark, not an explanation-preference benchmark.
Digital Socrates annotations are retained by src.uncertainty_study.data.audit_ds; do not fabricate paired human votes from mean ratings or unmatched annotators.

## Next milestones (not implemented)
1. Reproduce Lail (arXiv:2609.06444) from the official code, pin revision, report same budgets and held-out labels.
2. Inspect AI custom task: canonical A/B/tie outcomes, order swaps, fixed model revisions, draw seeds and raw logs. Preserve all draws; use existing Hugging Face ranker adapter for local models.
3. Paired interventions: relevant evidence vs matched irrelevant evidence, fixed target labels and rubric. Rubric changes that change target are a separate estimand.
4. Predict held-out human votes; compare log loss, Brier score, calibration and uncertainty responsiveness. Split by qid before tuning; bootstrap by qid.
5. Bayesian regression in PyMC only after conjugate baseline and real-data pilot. Compare acquisition against entropy, annotation count and random baselines.
6. Keep annotation acquisition and evidence acquisition separate costs. Evaluate benefit on held-out judgments; do not use target votes in prompts.

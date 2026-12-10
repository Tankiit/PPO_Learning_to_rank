# Shape Without Scale — experimental results

All four follow-up campaigns finished on 9 December 2026. Slurm recorded successful exits for all 136 tasks. The last analysis, for the published split, finished at 23:22 Paris time. The results below were verified on 10 December.

The main Pythia-70M study trained on 216 questions and evaluated on 54 held-out questions, with 12 candidates per question. All 27 primary configurations have three seeds. For unmasked ListNet, the mean centred participation ratio was 3.847 with shared heads and 3.862 with independent models. The independent models had 40.3 times the normalized Jensen–Shannon divergence of the shared heads. [Table 3, including MC dropout (LaTeX)](results/table3.tex) · [Machine-readable table](results/table3.json) · [Primary results by seed](results/table3_by_seed.csv)

| Paper | Result | Evidence |
|---|---|---|
| Table 3, GPT-4 held out of training | On each cohort, 0 of 27 configurations passed the error-detection criterion C4 across three seeds after both permutation tests and Holm correction. The first cohort holds out the source on 216 training questions. The second also holds out the 54 evaluation questions. C2 is reported as measured JS with an undefined decision threshold. | [Table 3](results/table3.csv) · [Risk–coverage results](results/fig4_loso_risk_coverage_by_seed.csv) |
| §7.5, MC dropout | All three 50-epoch replays failed the C3 stability criterion. Spearman correlations between epoch and width were −0.995, −0.996 and −0.997. Each replay reuses the saved draws at epochs 1, 10, 25 and 50 and samples new draws at the other 46 epochs. | [50-epoch trajectories](results/dropout_c3.json) · [Other MC metrics](results/table3_mc_by_seed.csv) |
| §7.6, e-SNLI provenance (Table 5) | The three-seed rerun covers 12 constructions and 1,000 groups. For shared ListNet, mean Spearman was −0.706 with all five candidates and −0.542 among the four template candidates. The original Modal results and the rerun with question-split checkpoints are separate cohorts. Human authorship remains confounded with the gold tier. | [New results by seed](results/table5_by_seed.csv) · [Historical Modal values](results/table5_reported.csv) |
| Shared backbone at 7B | Full fine-tuning of Mistral-7B-v0.3 used ListNet and five shared heads. Across three seeds the mean centred PR was 3.034 and normalized JS was 6.71 × 10⁻⁸, compared with 3.847 and 4.72 × 10⁻⁵ at 70M. | [Paired architectures by seed](results/scale_row_by_seed.csv) |
| §7.8, noise on training ratings | At σ = 0.20 neither construction reached the historical 20% entropy increase. Paired absolute entropy change was −0.001103 for shared heads (95% interval −0.001764 to −0.000448) and +0.000165 for independent models (−0.000178 to +0.000522). Intervals resample whole questions with the three seeds fixed. | [Target-noise results](results/table_target_noise.csv) · [Frozen analysis rules](../configs/arr/perturbation.yaml) |
| R4, training-set size and GPT-4 exposure | All 54 evaluations are complete. Shared-head disagreement decreased with more training questions. Independent-model disagreement was relatively stable. Increasing GPT-4 exposure showed no consistent decrease. Each group had nine candidates in training and three GPT-4 candidates at evaluation. | [Response summary](results/r4_response_summary.csv) · [Seed-level results](results/r4_seed_runs.csv) |
| Appendices E and F | Appendix E separates within-head and between-head dropout variance. Appendix F measures pooled and within-group separation on the archived RoBERTa MultiNLI campaign with three losses and five seeds. | [Dropout decomposition](results/mc_variance_by_seed.csv) · [Separation by seed and readout](results/separation_by_seed.csv) |

Table 4 reports the widths of independent ListNet predictions at four training epochs. [Table 4](results/table4_independent_listnet.csv)

## Replication on the published split (§7.3)

The 54 new fits filled the planned 30 method–seed pairs. On the 56 development groups with at least two candidates, all 30 new trajectories exceeded the C1 threshold (centred PR > 1.5) at every epoch. C3 requires a Spearman correlation above −0.9 between epoch and mean probability width. It passed in 14 of the 30 trajectories, including 8 of 24 shared-model trajectories and all 6 independent MSE ensembles. Ranking metrics use the 52 groups with varying target scores. The historical report accounts for the other 42 method–seed pairs. Four-seed coverage across the two sources supports reporting run counts. The trajectory-level C1 and C3 results here apply to the 30 new CRIL pairs. [New results by seed](results/published_split_by_seed.csv) · [Trajectories and historical coverage](results/published_split.json) · [Historical report, section 8](https://github.com/Tankiit/PPO_Learning_to_rank/blob/fec746b30be74e5c5eadece43176cc582ff5c580/arr_report.md)

## Training-set size with 12 candidates (§7.8)

The control changes the number of training questions while retaining all 12 candidates per question. Each cell below is the mean over the same three seeds on the fixed 54-question holdout. The 25% and 50% subsets required 36 new fits. The full-data column reuses six archived evaluations.

| ListNet construction and metric | 54 training questions (25%) | 108 (50%) | 216 (100%) | Relative change, 25% to 100% |
|---|---:|---:|---:|---:|
| Shared heads, JS/log(12) | 0.0005371 | 0.0002102 | 0.0000472 | −91.2% |
| Independent models, JS/log(12) | 0.0017398 | 0.0018426 | 0.0019020 | +9.3% |
| Shared heads, NDCG@5 | 0.6717 | 0.6785 | 0.6642 | −1.1% |
| Independent models, NDCG@5 | 0.6744 | 0.6916 | 0.6994 | +3.7% |

The prespecified ±20% rule classified independent JS and both NDCG changes as flat. Shared JS decreased at each step. All four endpoint predictions failed. The data therefore support the shape–magnitude dissociation and give no evidence that independent-model disagreement shrinks as more training questions become available. [Measurements by seed and endpoint verdicts](results/dose12.json) · [Protocol](../configs/arr/perturbation.yaml)

## Reproduction artifacts

The [experiment scripts](../scripts) and [CRIL submission files](../cluster/cril) accompany the numerical exports above. On the project machine, `runs/paper_completion_20261208/` contains the LOSO, target-noise, Mistral and appendix analyses. Under `runs/paper_completion_20261209/`, the launch record is `lancement.md`, the collector snapshot is `etat.json`, and the four analysis directories are `dropout/`, `esnli_qid/`, `dose12/` and `published/`. The CRIL project has the same campaign directory names under its `runs/` directory and retains the checkpoints. The shared project stores the original Pythia and R4 analyses under `runs/tier2_pythia/uncertainty_analysis/`, `runs/r4_exposure/loso_analysis/` and `runs/r4_exposure/dose_analysis/`.

The final check matched the hashes of all 1,500 epoch prediction files in the replication. An independent CPU calculation from the 48 final prediction files reproduced the dose and replication metrics to within 4 × 10⁻¹⁴. The local verification record is `runs/paper_completion_20261209/verification_finale.json`. To regenerate Table 3 on the project machine, run the following command at the repository root.

```bash
venv/bin/python -m scripts.build_tables \
  --share /media/data/share/PPO_Learning_to_rank/ARR_Oct_2026_experiments \
  --tier2 runs/tier2_pythia \
  --mc-analysis runs/paper_completion_20261208/dropout_analysis \
  --mc-replay runs/paper_completion_20261209/dropout/results.json \
  --noise-results runs/paper_completion_20261208/noise/paired_noise_results.json \
  --full-loso runs/paper_completion_20261208/loso_full/results.json \
  --output runs/paper_completion_20261209/tables_final
```

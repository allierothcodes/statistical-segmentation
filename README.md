# Statistical Segmentation & Model Validation

**Can a reproducible clustering solution still be an arbitrary partition of continuous heterogeneity?**

A quantitative research project using UCI Online Retail II to assess unsupervised segmentation through internal separation, resampling stability, method sensitivity, simulated benchmarks, temporal reproducibility and downstream predictive value.

![Research summary](results/research_summary.svg)

## Findings

| Diagnostic | Result |
|---|---:|
| 2010 baseline customers / holdout | 2,548 / 637 |
| 2011 baseline customers | 2,460 |
| Reference solution | K-means, 2 clusters |
| Held-out silhouette | 0.386 |
| Median subsample ARI (reference) | 0.981 |
| Unimodal Gaussian null median silhouette / stability ARI | 0.328 / 0.966 |
| Separated simulation median silhouette / true-label ARI | 0.836 / 1.000 |
| 2011 independently refit partition ARI | 0.984 |
| Same-customer cross-year ARI | 0.131 |

A reproducible low/high activity partition describes important differences in subsequent purchasing. But removing the log transformation yields a much higher silhouette (0.726) and an almost completely different partition (ARI 0.003), isolating only two holdout customers. A unimodal Gaussian benchmark also produces stable clusters. The evidence supports descriptive segmentation, not a claim that customers belong to fundamentally discrete types.

![External validation](results/external_validation.svg)

In the 1,094-customer 2011 cohort not present in the 2010 baseline, continuous-feature logistic regression produced Brier 0.2184 versus segment-only Brier 0.2281. Adding segment indicators yielded 0.2183, a negligible improvement; the conditional paired bootstrap interval includes zero. Continuous measures are preferred for this particular prediction task, not necessarily all business decisions.

## Reproduce

Python 3.11–3.12; no credentials or paid services. Source archive download is approximately 44 MB; parsing takes time.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,notebook]'
python -m pytest -q
python -m segmentation.experiment --prepare --reps 20 --out reproduced
python scripts/verify.py --source --results reproduced
python scripts/plot_results.py --results reproduced
```

Compare generated CSVs and metadata against the committed `results/` folder; allow minor numerical differences across systems. Source checks require the downloaded workbook. To regenerate from already prepared local data, omit `--prepare`. Open the notebook with `jupyter lab notebooks/research.ipynb` from repository root; it reads committed results and gives reproduction commands.

## Structure

- `src/segmentation/data.py`: checksum-pinned download, exclusions and customer features.
- `src/segmentation/models.py`: fit-only feature pipelines and estimators.
- `src/segmentation/experiment.py`: candidate grid, repeat fits, sensitivity, simulations and downstream/temporal tests.
- `scripts/verify.py`: independent direct silhouette and probability metric calculations, source spot checks.
- `scripts/plot_results.py`: reproducible charts.
- `results/`: machine-readable experimental evidence.
- `docs/design.md`: alternatives, design, provenance and threats to validity.
- `docs/findings.md`: interpretation, limitations and numerical results.
- `docs/website-case-study.md`, `docs/handoff.md`: portfolio materials.
- `tests/`, `.github/workflows/ci.yml`: automated unit and synthetic integration tests.

## Data attribution and scope

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5CG6D). CC BY 4.0. Analysis outputs are adaptations of the data under that license. The original archive and customer-ID-level aggregates are not committed. Analyses use only observed positive UK purchases from historical windows; they do not measure net revenue, causal marketing impact or population-wide retention. See design notes for exclusions and licensing.

AI assisted research design, coding, documentation and verification; the portfolio owner must review and independently reproduce the work before public publication. No employer data or proprietary logic was used.

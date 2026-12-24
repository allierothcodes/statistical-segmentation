# GitHub Portfolio Sprint — Project 05 handoff

Project: Statistical Segmentation & Model Validation
Proposed private repository: allierothcodes/statistical-segmentation

Objective: Investigate whether unsupervised algorithms identify meaningful, reproducible population structures, separating clustering stability from methodological sensitivity and downstream usefulness.

Research: Compared four UCI datasets and selected Online Retail II (CC BY 4.0); parsed 1,067,371 source rows and built matched 2010/2011 UK customer cohorts (2,548 and 2,460). Developed a modular Python package with checksum-pinned acquisition, audited feature construction, K-means and diagonal/full Gaussian mixtures (k=2–6), 20 repeated initializations and 20 subsampling experiments per configuration, seven feature/preprocessing representations, Gaussian null and positive controls, temporal validation and repeat-purchase evaluation.

Key result: The two-cluster K-means reference had a held-out silhouette of 0.386 and median subsampling ARI of 0.981; nevertheless, raw standardization produced a silhouette of 0.726 with near-zero ARI versus reference and only two customers in the smaller held-out group. Temporal model refit ARI was 0.984 but same-customer cross-year membership ARI was 0.131. Continuous features outperformed segment-only repeat-purchase prediction in the 2011 non-overlapping cohort (Brier 0.218 vs 0.228), and adding segments barely improved continuous predictions. A stable operational partition is not sufficient evidence of discrete latent population types.

Deliverables: package, documented source/limitations, experiment CSVs, independent metric recomputation and raw-source spot checks, charts, one research notebook, tests, GitHub Actions configuration and website case study.

Status: development and local execution completed in the assistant workspace; owner local replication and publication approval remain outstanding. Remote repository creation/upload and CI status must be confirmed separately before marking remotely verified.

# Website case study

**Title:** Statistical Segmentation & Model Validation

**Category:** Data Science & Analytics

**Status:** Completed development (private; local review pending)

**Year:** 2026

**Cover:** research_summary.png (four-panel analytical visual; crop if necessary)

**Technology tags:** Python, Statistical Modeling, Unsupervised Learning, Scikit-learn, Experimental Design, Model Validation, Pandas

**Short collection description**

A reproducible statistical research framework investigating whether unsupervised segmentation methods identify meaningful population structures and how methodological decisions influence the stability, interpretability and predictive usefulness of customer segments.

**Detailed case study**

This independent research project investigates the reliability of unsupervised segmentation using two years of publicly available transactional data from a UK-based online retailer. Rather than treating clustering as a descriptive exercise, the study examines whether identified customer groups reflect reproducible population structure or are primarily a consequence of modeling assumptions and feature representation.

The research framework converts transaction-level observations into customer-level behavioral profiles across matched historical periods. K-means and Gaussian mixture models are evaluated across alternative cluster counts, preprocessing strategies and feature representations using internal validation metrics, repeated estimation, subsampling and label-invariant measures of agreement. Controlled unimodal and separated-data simulations provide additional context for interpreting clustering results.

Temporal validation and an independent future purchase outcome assess whether the segments remain meaningful outside the original development sample. The study additionally compares discrete segmentation with continuous behavioral measures in a repeat-purchase prediction task. Results show that a highly stable two-segment solution can capture meaningful purchasing differences while remaining sensitive to alternative methodological choices; continuous features retain greater predictive information than the discrete segments alone.

The project demonstrates the importance of distinguishing computational stability, statistical evidence of population structure and practical usefulness when developing and validating unsupervised models. The reproducible Python package includes documented data provenance, statistical experiments, analytical visualizations, a research notebook, automated tests and continuous integration configuration.

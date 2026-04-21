# MLPractice: Genomics ML quick project

This repo is set up for a small end-to-end genomics machine learning project using public gene-expression data.

## Dataset
Primary dataset: **GSE113957**
- Human dermal fibroblasts
- RNA-seq
- 143 samples
- Ages 1 to 94
- Includes healthy samples and progeria samples

The project focuses on a leakage-aware aging phenotype prediction workflow:
- data download
- QC and PCA
- batch/confounder inspection
- Elastic Net baseline
- Random Forest comparison
- interpretability via coefficients and feature importance

## Expected outputs
When the pipeline is run, it writes artifacts under `results/`:
- PCA plots
- model metrics
- top features / genes
- fitted model objects

## How to run
1. Install dependencies from `requirements.txt`
2. Run the analysis script in `src/age_expression_project.py`

The first run downloads GEO metadata and the processed expression table into `data/raw/`.

## Notes
- The project is intentionally small and interview-friendly.
- It is designed to highlight confounding checks, proper validation, and interpretability rather than deep learning.

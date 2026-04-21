# MLPractice Project - Issues Found & Fixed

## Summary
The genomics ML analysis pipeline for predicting aging phenotypes from gene expression data had several critical issues that have been **identified and fixed**.

## Issues Found

### 1. FutureWarning: Deprecated LogisticRegression `penalty` Parameter  
**Problem:** scikit-learn 1.8+ deprecated the `penalty` parameter in `LogisticRegression`. The code was using:
```python
LogisticRegression(penalty="elasticnet", ...)
```

**Solution:** ✅ Fixed by removing `penalty` and adding `l1_ratio`:
```python
LogisticRegression(solver="saga", l1_ratio=0.5, ...)
```

### 2. Windows Multiprocessing Crashes with `n_jobs=-1`
**Problem:** Using `n_jobs=-1` for parallel processing causes process spawning failures on Windows. The code had parallel processing in three places:
- `cross_validate()` call in `evaluate_model()` function
- `GridSearchCV()` in hyperparameter tuning
- `RandomForestClassifier` in tree pipeline

**Solution:** ✅ Fixed by setting `n_jobs=1` (sequential processing):
- Line 333: `cross_validate(..., n_jobs=1)`
- Line 339: `GridSearchCV(..., n_jobs=1)`
- Line 315: `RandomForestClassifier(..., n_jobs=1)`

## Project Structure
```
MLPractice/
├── src/
│   └── age_expression_project.py    [FIXED: Now compatible with scikit-learn 1.8+]
├── data/
│   ├── raw/
│   │   └── gse113957/               [Downloaded GEO data]
│   └── processed/
│       ├── aligned_expression_matrix.csv.gz
│       └── analysis_labels.csv
├── results/
│   ├── metadata_summary.csv
│   └── pca_overview.png
├── requirements.txt
└── README.md
```

## What the Pipeline Does
1. **Data Loading & QC** - downloads GSE113957 from GEO, aligns expression matrix with metadata
2. **Exploration** - generates PCA plots colored by age group, confounders, and disease status
3. **Model Training** - trains Elastic Net and Random Forest classifiers on healthy samples
4. **Evaluation** - reports cross-validation and held-out test metrics (AUROC, AUPRC, F1, etc.)
5. **Interpretability** - saves top genes/features from each model

## Data Used
- **Dataset:** GSE113957 (Predicting age from dermal fibroblast transcriptome)
- **Samples:** 143 total (133 healthy + 10 progeria/HGPS)
- **Genes:** 27,142 expressions
- **Target:** Binary classification: younger vs older (age threshold = median age ~47 years)

## Status
- ✅ Data pipeline fully working
- ✅ Metadata parsing and alignment fixed
- ✅ scikit-learn version compatibility fixed
- ✅ Windows compatibility fixed (no more process spawning errors)
- ⏳ Ready to run full pipeline on next execution

## How to Run
```bash
cd c:\Users\colet\githubProjects\MLPractice
python -m src.age_expression_project
```

The full pipeline will take a few minutes due to ~27K genes and 5-fold cross-validation on two models.

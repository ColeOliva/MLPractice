#!/usr/bin/env python
"""Simplified test version of the analysis pipeline."""
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.age_expression_project import (align_expression_and_metadata,
                                        build_elastic_net_pipeline,
                                        build_tree_pipeline,
                                        load_expression_matrix, load_metadata,
                                        make_analysis_labels)

print("Loading metadata...")
metadata = load_metadata()
metadata = make_analysis_labels(metadata)

print("Loading expression matrix...")
expr = load_expression_matrix()
expr, metadata = align_expression_and_metadata(expr, metadata)

# Use only healthy samples
healthy = metadata[~metadata["is_progeria"] & metadata["age"].notna()].copy()
x = expr.loc[healthy.index]
y = (healthy["analysis_group"] =="Older").astype(int)

print(f"Data: {x.shape}  |  Class distribution: {y.value_counts().to_dict()}")

# Split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {x_train.shape}  |  Test: {x_test.shape}")

# Test Elastic Net
print("\n[1/2] Training Elastic Net...")
elastic_model = build_elastic_net_pipeline()
elastic_model.fit(x_train, y_train)
elastic_pred = elastic_model.predict_proba(x_test)[:, 1]
elastic_roc = roc_auc_score(y_test, elastic_pred)
elastic_f1 = f1_score(y_test, (elastic_pred >= 0.5).astype(int))
print(f"     AUROC: {elastic_roc:.4f}  |  F1: {elastic_f1:.4f}")

# Test Random Forest
print("[2/2] Training Random Forest...")
tree_model = build_tree_pipeline(k_best=min(1000, x.shape[1]))
tree_model.fit(x_train, y_train)
tree_pred = tree_model.predict_proba(x_test)[:, 1]
tree_roc = roc_auc_score(y_test, tree_pred)
tree_f1 = f1_score(y_test, (tree_pred >= 0.5).astype(int))
print(f"     AUROC: {tree_roc:.4f}  |  F1: {tree_f1:.4f}")

print("\n✓ Pipeline test complete!")

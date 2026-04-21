#!/usr/bin/env python3
"""Debug script to isolate where model training fails."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42

try:
    print("Step 1: Loading preprocessed data...")
    expr = pd.read_csv("data/processed/aligned_expression_matrix.csv.gz", compression="infer", index_col=0)
    labels = pd.read_csv("data/processed/analysis_labels.csv", index_col=0)
    print(f"  Expression shape: {expr.shape}")
    print(f"  Labels shape: {labels.shape}")
    
    print("\nStep 2: Filtering to healthy samples...")
    healthy_idx = ~labels["is_progeria"] & labels["age"].notna()
    x = expr.loc[healthy_idx]
    y = (labels.loc[healthy_idx, "analysis_group"] == "Older").astype(int)
    print(f"  Healthy samples: {x.shape[0]}")
    
    print("\nStep 3: Train/test split...")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"  Train set: {x_train.shape}")
    print(f"  Test set: {x_test.shape}")
    
    print("\nStep 4: Building pipeline...")
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            solver="saga",
            class_weight="balanced",
            max_iter=10000,
            random_state=SEED,
            l1_ratio=0.5,
        )),
    ])
    print("  Pipeline built successfully")
    
    print("\nStep 5: Fitting model (this may take a few minutes)...")
    pipeline.fit(x_train, y_train)
    print(f"  Model fit complete")
    print(f"  Train score: {pipeline.score(x_train, y_train):.4f}")
    print(f"  Test score: {pipeline.score(x_test, y_test):.4f}")
    
    print("\nStep 6: Done!")
    
except Exception as e:
    print(f"\nERROR at some step: {type(e).__name__}: {e}", file=sys.stderr)
    import traceback
    traceback.print_exc()
    sys.exit(1)

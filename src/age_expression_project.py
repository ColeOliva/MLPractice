from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Iterable

import GEOparse
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
DATASET = "GSE113957"
RAW_SUBDIR = "gse113957"
SERIES_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE113nnn/GSE113957/suppl/"
    "GSE113957_fpkm.txt.gz"
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def raw_dir() -> Path:
    return repo_root() / "data" / "raw" / RAW_SUBDIR


def processed_dir() -> Path:
    return repo_root() / "data" / "processed"


def results_dir() -> Path:
    return repo_root() / "results"


def ensure_dirs() -> None:
    for path in [raw_dir(), processed_dir(), results_dir()]:
        path.mkdir(parents=True, exist_ok=True)


def download_file(url: str, destination: Path) -> Path:
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    import requests

    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    return destination


def first_scalar(value: object) -> str:
    if isinstance(value, list):
        return str(value[0]) if value else ""
    if value is None:
        return ""
    return str(value)


def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def parse_characteristics(values: object) -> dict[str, str]:
    parsed: dict[str, str] = {}
    if not isinstance(values, list):
        values = [values]

    for item in values:
        if not item:
            continue
        text = str(item).strip()
        if ":" not in text:
            continue
        key, value = text.split(":", 1)
        parsed[slugify(key)] = value.strip()
    return parsed


def normalize_text(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def extract_age(row: pd.Series) -> float:
    search_fields: list[str] = []
    for key in ["age", "title", "source_name_ch1", "characteristics_blob"]:
        if key in row and pd.notna(row[key]):
            search_fields.append(str(row[key]))

    # First try explicit age fields.
    for field in search_fields:
        patterns = [
            r"\bage\s*[:=]?\s*(?P<age>\d+(?:\.\d+)?)",
            r"(?P<age>\d+(?:\.\d+)?)\s*(?:yr|yrs|year|years|y/o|yo)\b",
            r"(?P<age>\d+(?:\.\d+)?)\s*[-_ ]?year",
        ]
        for pattern in patterns:
            match = re.search(pattern, field, flags=re.IGNORECASE)
            if match:
                return float(match.group("age"))

    # Fallback: search any number next to common age-like text.
    for field in search_fields:
        match = re.search(r"(?P<age>\d+(?:\.\d+)?)", field)
        if match and any(token in field.lower() for token in ["age", "yr", "year"]):
            return float(match.group("age"))

    return np.nan


def load_metadata() -> pd.DataFrame:
    ensure_dirs()
    gse = GEOparse.get_GEO(geo=DATASET, destdir=str(raw_dir()), silent=True)

    rows: list[dict[str, object]] = []
    for gsm_name, gsm in gse.gsms.items():
        row: dict[str, object] = {"gsm": gsm_name}
        for key, value in gsm.metadata.items():
            if key == "characteristics_ch1":
                row["characteristics_blob"] = " | ".join(str(item) for item in value)
                row.update(parse_characteristics(value))
            else:
                row[key] = " | ".join(str(item) for item in value) if isinstance(value, list) else value
        row.setdefault("title", gsm.metadata.get("title", [gsm_name])[0])
        row.setdefault("source_name_ch1", first_scalar(gsm.metadata.get("source_name_ch1", "")))
        sample_fields = [row.get("title", ""), row.get("source_name_ch1", ""), row.get("characteristics_blob", ""), row.get("disease", "")]
        row["text_blob"] = " ".join(str(value) for value in sample_fields if value is not None).lower()
        rows.append(row)

    metadata = pd.DataFrame(rows).set_index("gsm")
    metadata["age"] = metadata.apply(extract_age, axis=1)
    metadata["is_progeria"] = metadata["text_blob"].str.contains("progeria|hgps", regex=True, na=False)

    # Clean up a few common demographic fields when present.
    for col in ["sex", "gender", "batch", "tissue", "cell_type", "platform"]:
        if col in metadata.columns:
            metadata[col] = metadata[col].astype(str).str.strip()

    return metadata


def load_expression_matrix() -> pd.DataFrame:
    expr_path = download_file(SERIES_URL, raw_dir() / "GSE113957_fpkm.txt.gz")
    expr = pd.read_csv(expr_path, sep="\t", compression="infer")

    first_col = expr.columns[0]
    expr = expr.rename(columns={first_col: "gene"})
    expr["gene"] = expr["gene"].astype(str)
    expr = expr.dropna(subset=["gene"]).set_index("gene")
    expr.columns = [str(col).strip() for col in expr.columns]
    expr = expr.apply(pd.to_numeric, errors="coerce")
    expr = expr.groupby(expr.index).mean()
    return expr


def orient_expression(expr: pd.DataFrame, sample_index: Iterable[str]) -> pd.DataFrame:
    sample_index = pd.Index(sample_index)
    col_overlap = len(sample_index.intersection(expr.columns))
    row_overlap = len(sample_index.intersection(expr.index))
    if row_overlap > col_overlap:
        expr = expr.T
    return expr


def align_expression_and_metadata(expr: pd.DataFrame, metadata: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    expr = orient_expression(expr, metadata.index)

    common = metadata.index.intersection(expr.columns)
    if len(common) == 0:
        title_map = {normalize_text(title): gsm for gsm, title in metadata["title"].items()}
        expr_map = {normalize_text(col): col for col in expr.columns}
        mapped = [expr_map[key] for key in expr_map.keys() if key in title_map]
        if mapped:
            rename_map = {col: title_map[normalize_text(col)] for col in expr.columns if normalize_text(col) in title_map}
            expr = expr.rename(columns=rename_map)
            common = metadata.index.intersection(expr.columns)

    if len(common) == 0:
        raise ValueError("Could not align expression columns to GEO sample IDs or titles.")

    expr = expr.loc[:, common].T
    aligned_meta = metadata.loc[common].copy()
    expr = expr.loc[aligned_meta.index]
    return expr, aligned_meta


def make_analysis_labels(metadata: pd.DataFrame) -> pd.DataFrame:
    meta = metadata.copy()
    healthy = meta[~meta["is_progeria"] & meta["age"].notna()].copy()
    if healthy.empty:
        raise ValueError("No healthy samples with age labels were found.")

    age_threshold = float(healthy["age"].median())
    meta["analysis_group"] = np.where(
        meta["is_progeria"],
        "Progeria",
        np.where(meta["age"] >= age_threshold, "Older", "Younger"),
    )
    meta["age_threshold"] = age_threshold
    return meta


def choose_confounder_column(metadata: pd.DataFrame) -> str | None:
    for candidate in ["sex", "gender", "batch", "source_name_ch1", "tissue", "cell_type"]:
        if candidate in metadata.columns and metadata[candidate].nunique(dropna=True) > 1:
            return candidate
    return None


def save_metadata_summary(metadata: pd.DataFrame) -> None:
    summary = pd.DataFrame(
        {
            "field": metadata.columns,
            "non_null": [metadata[col].notna().sum() for col in metadata.columns],
            "unique_values": [metadata[col].nunique(dropna=True) for col in metadata.columns],
        }
    ).sort_values(["unique_values", "field"], ascending=[False, True])
    summary.to_csv(results_dir() / "metadata_summary.csv", index=False)


def plot_pca(expr: pd.DataFrame, metadata: pd.DataFrame) -> None:
    meta = metadata.copy()
    top_var_genes = expr.var(axis=0).sort_values(ascending=False).head(min(1000, expr.shape[1])).index
    x = expr.loc[:, top_var_genes].fillna(expr.median())
    x_scaled = StandardScaler().fit_transform(x)
    pcs = PCA(n_components=2, random_state=SEED).fit_transform(x_scaled)
    pca_df = meta.loc[x.index, ["analysis_group", "is_progeria"]].copy()
    pca_df["confounder"] = choose_confounder_column(meta)
    pca_df["pc1"] = pcs[:, 0]
    pca_df["pc2"] = pcs[:, 1]
    if pca_df["confounder"].iloc[0] is not None:
        pca_df["confounder_values"] = meta.loc[x.index, pca_df["confounder"].iloc[0]].astype(str)
    else:
        pca_df["confounder_values"] = "Unknown"

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    sns.scatterplot(data=pca_df, x="pc1", y="pc2", hue="analysis_group", ax=axes[0], s=50, palette="Set2")
    axes[0].set_title("PCA by age group")
    axes[0].legend(loc="best")

    sns.scatterplot(data=pca_df, x="pc1", y="pc2", hue="is_progeria", ax=axes[1], s=50, palette="Set1")
    axes[1].set_title("PCA by progeria status")
    axes[1].legend(loc="best")

    sns.scatterplot(data=pca_df, x="pc1", y="pc2", hue="confounder_values", ax=axes[2], s=50)
    axes[2].set_title(f"PCA by {pca_df['confounder'].iloc[0] or 'unknown confounder'}")
    axes[2].legend(loc="best", fontsize="small")

    for ax in axes:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")

    fig.suptitle("GSE113957 exploratory PCA", fontsize=14)
    fig.savefig(results_dir() / "pca_overview.png", dpi=200)
    plt.close(fig)


def build_elastic_net_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold()),
            ("kbest", SelectKBest(score_func=f_classif, k=1500)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    solver="saga",
                    class_weight="balanced",
                    max_iter=10000,
                    random_state=SEED,
                    l1_ratio=0.5,
                    tol=0.01,
                ),
            ),
        ]
    )


def build_tree_pipeline(k_best: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold()),
            ("kbest", SelectKBest(score_func=f_classif, k=k_best)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=500,
                    class_weight="balanced_subsample",
                    random_state=SEED,
                    n_jobs=1,
                ),
            ),
        ]
    )


def evaluate_model(name: str, model: Pipeline, x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame, y_test: pd.Series) -> tuple[pd.DataFrame, Pipeline]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_validate(
        model,
        x_train,
        y_train,
        cv=cv,
        scoring={"roc_auc": "roc_auc", "average_precision": "average_precision", "f1": "f1", "balanced_accuracy": "balanced_accuracy"},
        n_jobs=-1,
    )

    if isinstance(model.named_steps.get("clf"), LogisticRegression):
        param_grid = {"clf__C": [0.01, 0.1, 1.0, 3.0, 10.0], "clf__l1_ratio": [0.1, 0.5, 0.9]}
        search = GridSearchCV(model, param_grid=param_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        search.fit(x_train, y_train)
        best_model = search.best_estimator_
    else:
        model.fit(x_train, y_train)
        best_model = model

    probas = best_model.predict_proba(x_test)[:, 1]
    preds = (probas >= 0.5).astype(int)

    test_metrics = pd.DataFrame(
        [
            {
                "model": name,
                "split": "test",
                "roc_auc": roc_auc_score(y_test, probas),
                "average_precision": average_precision_score(y_test, probas),
                "f1": f1_score(y_test, preds),
                "accuracy": accuracy_score(y_test, preds),
                "balanced_accuracy": balanced_accuracy_score(y_test, preds),
            }
        ]
    )
    cv_metrics = pd.DataFrame(
        [
            {
                "model": name,
                "split": "cv_mean",
                "roc_auc": cv_scores["test_roc_auc"].mean(),
                "average_precision": cv_scores["test_average_precision"].mean(),
                "f1": cv_scores["test_f1"].mean(),
                "accuracy": np.nan,
                "balanced_accuracy": cv_scores["test_balanced_accuracy"].mean(),
            }
        ]
    )
    return pd.concat([cv_metrics, test_metrics], ignore_index=True), best_model


def save_curve_plot(y_true: pd.Series, probabilities: np.ndarray, output_path: Path, title: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    axes[0].plot(fpr, tpr, label=f"AUROC = {roc_auc_score(y_true, probabilities):.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title(f"ROC: {title}")
    axes[0].legend(loc="lower right")

    axes[1].plot(recall, precision, label=f"AUPRC = {average_precision_score(y_true, probabilities):.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"Precision-recall: {title}")
    axes[1].legend(loc="lower left")

    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_elastic_net_importance(model: Pipeline, feature_names: pd.Index, output_path: Path) -> None:
    clf = model.named_steps["clf"]
    coefs = clf.coef_.ravel()
    features = feature_names
    if "var" in model.named_steps:
        features = features[model.named_steps["var"].get_support()]
    if "kbest" in model.named_steps:
        features = features[model.named_steps["kbest"].get_support()]
        
    importance = pd.DataFrame(
        {
            "gene": features,
            "coefficient": coefs,
            "abs_coefficient": np.abs(coefs),
        }
    ).sort_values("abs_coefficient", ascending=False)
    importance.to_csv(output_path, index=False)


def save_tree_importance(model: Pipeline, feature_names: pd.Index, output_path: Path) -> None:
    features = feature_names
    if "var" in model.named_steps:
        features = features[model.named_steps["var"].get_support()]
    if "kbest" in model.named_steps:
        features = features[model.named_steps["kbest"].get_support()]
        
    importances = model.named_steps["clf"].feature_importances_
    feature_table = pd.DataFrame(
        {
            "gene": features,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)
    feature_table.to_csv(output_path, index=False)


def main() -> None:
    ensure_dirs()
    print(f"Loading GEO metadata for {DATASET}...")
    metadata = load_metadata()
    metadata = make_analysis_labels(metadata)

    print("Downloading and loading expression matrix...")
    expr = load_expression_matrix()
    expr, metadata = align_expression_and_metadata(expr, metadata)

    save_metadata_summary(metadata)

    healthy = metadata[~metadata["is_progeria"] & metadata["age"].notna()].copy()
    x = expr.loc[healthy.index]
    y = (healthy["analysis_group"] == "Older").astype(int)

    analysis_payload = healthy[["age", "analysis_group", "is_progeria"]].copy()
    analysis_payload.to_csv(processed_dir() / "analysis_labels.csv")
    x.to_csv(processed_dir() / "aligned_expression_matrix.csv.gz", compression="gzip")

    print(f"Healthy samples used for modeling: {x.shape[0]}")
    print(f"Genes retained: {x.shape[1]}")
    print(f"Age threshold for the binary label: {healthy['age_threshold'].iloc[0]:.2f}")

    plot_pca(expr, metadata)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )

    elastic_net = build_elastic_net_pipeline()
    elastic_results, best_elastic = evaluate_model("elastic_net", elastic_net, x_train, y_train, x_test, y_test)
    elastic_results.to_csv(results_dir() / "elastic_net_metrics.csv", index=False)

    save_elastic_net_importance(best_elastic, x.columns, results_dir() / "elastic_net_top_genes.csv")

    elastic_probs = best_elastic.predict_proba(x_test)[:, 1]
    save_curve_plot(y_test, elastic_probs, results_dir() / "elastic_net_curves.png", "Elastic Net")

    tree_k = max(50, min(1500, int((x.nunique(axis=0) > 1).sum())))
    tree_model = build_tree_pipeline(tree_k)
    tree_results, best_tree = evaluate_model("random_forest", tree_model, x_train, y_train, x_test, y_test)
    tree_results.to_csv(results_dir() / "random_forest_metrics.csv", index=False)

    save_tree_importance(best_tree, x.columns, results_dir() / "random_forest_top_features.csv")

    tree_probs = best_tree.predict_proba(x_test)[:, 1]
    save_curve_plot(y_test, tree_probs, results_dir() / "random_forest_curves.png", "Random Forest")

    metrics = pd.concat([elastic_results, tree_results], ignore_index=True)
    metrics.to_csv(results_dir() / "model_metrics.csv", index=False)

    joblib.dump(best_elastic, results_dir() / "elastic_net_model.joblib")
    joblib.dump(best_tree, results_dir() / "random_forest_model.joblib")

    print("\nModel comparison on the held-out test set:")
    print(metrics[metrics["split"] == "test"].sort_values("roc_auc", ascending=False).to_string(index=False))

    print("\nDone. Artifacts were written to results/ and data/processed/.")


if __name__ == "__main__":
    main()

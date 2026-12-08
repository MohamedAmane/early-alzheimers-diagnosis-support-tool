"""Train Random Forest and XGBoost on ResNet50 embeddings + clinical variables.

Target: 3 classes derived from the Clinical Dementia Rating (CDR)
    0 -> CDR 0 (non-demented), 1 -> CDR 0.5 (very mild), 2 -> CDR >= 1 (mild/moderate)

Evaluation: the first fold of a StratifiedGroupKFold(5) grouped by subject, so that
no subject has slices in both the training and the test set.

Outputs: trained models (--models-dir), metrics JSON and figures (--assets-dir).
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import (accuracy_score, auc, classification_report,  # noqa: E402
                             confusion_matrix, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.preprocessing import LabelEncoder, label_binarize  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

CLASS_NAMES = ["CDR 0 (non-demented)", "CDR 0.5 (very mild)", "CDR >= 1 (mild/moderate)"]
NUMERIC_COLUMNS = ["Age", "MMSE", "nWBV", "eTIV"]
CLINICAL_FEATURES = ["Age", "MMSE", "M/F_Code", "nWBV", "eTIV"]
CLINICAL_NAMES = ["Age", "MMSE", "Sex", "nWBV", "eTIV"]
N_IMAGE_FEATURES = 2048
SEED = 42


def cdr_to_class(cdr: float) -> int:
    if cdr == 0.0:
        return 0
    if cdr == 0.5:
        return 1
    return 2


def load_data(features_dir: Path):
    """Keep slices with a CDR, impute clinical gaps, append clinical columns to image features."""
    X_images = np.load(features_dir / "X_features_oasis.npy")
    labels = pd.read_csv(features_dir / "y_labels_oasis.csv")

    has_cdr = labels["CDR"].notna()
    X_images = X_images[has_cdr]
    labels = labels[has_cdr].reset_index(drop=True)

    imputer = SimpleImputer(strategy="mean")
    labels[NUMERIC_COLUMNS] = imputer.fit_transform(labels[NUMERIC_COLUMNS])
    labels["M/F_Code"] = LabelEncoder().fit_transform(labels["M/F"])

    X = np.concatenate((X_images, labels[CLINICAL_FEATURES].values), axis=1)
    y = labels["CDR"].apply(cdr_to_class).values
    return X, y, labels["ID"], imputer


def feature_name(index: int) -> str:
    return f"img_{index}" if index < N_IMAGE_FEATURES else CLINICAL_NAMES[index - N_IMAGE_FEATURES]


def evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    roc = {}
    for k in range(3):
        fpr, tpr, _ = roc_curve(y_bin[:, k], y_prob[:, k])
        roc[k] = (fpr, tpr, auc(fpr, tpr))
    importances = model.feature_importances_
    top = np.argsort(importances)[::-1][:10]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "report": classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "roc": roc,
        "top_features": [(feature_name(i), float(importances[i])) for i in top],
        "text_report": classification_report(y_test, y_pred, target_names=CLASS_NAMES),
    }


def plot_results(results: dict, assets_dir: Path) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 5.5))
    for ax, (name, res) in zip(axes, results.items()):
        sns.heatmap(res["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        ax.set_title(f"{name} - accuracy {res['accuracy'] * 100:.2f}%")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(assets_dir / "confusion_matrices.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(results), figsize=(6.5 * len(results), 5))
    for ax, (name, res) in zip(axes, results.items()):
        for k, color in zip(range(3), ["tab:blue", "tab:orange", "tab:red"]):
            fpr, tpr, area = res["roc"][k]
            ax.plot(fpr, tpr, color=color, lw=2, label=f"{CLASS_NAMES[k]} (AUC={area:.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(f"{name} - one-vs-rest ROC")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(assets_dir / "roc_curves.png", dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RF and XGBoost on hybrid features.")
    parser.add_argument("--features-dir", default="data/features")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--assets-dir", default="assets")
    args = parser.parse_args()
    models_dir, assets_dir = Path(args.models_dir), Path(args.assets_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    X, y, groups, imputer = load_data(Path(args.features_dir))
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test, y_train, y_test = X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    def subjects_per_class(idx):
        per_subject = pd.DataFrame({"ID": groups.values[idx], "y": y[idx]}).drop_duplicates("ID")
        return {CLASS_NAMES[k]: int(v) for k, v in per_subject["y"].value_counts().sort_index().items()}

    split_info = {
        "train_slices": int(len(train_idx)), "test_slices": int(len(test_idx)),
        "train_subjects": int(groups.iloc[train_idx].nunique()),
        "test_subjects": int(groups.iloc[test_idx].nunique()),
        "train_subjects_per_class": subjects_per_class(train_idx),
        "test_subjects_per_class": subjects_per_class(test_idx),
        "test_slices_per_class": {CLASS_NAMES[k]: int(v) for k, v in enumerate(np.bincount(y_test))},
    }
    print(json.dumps(split_info, indent=2))

    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)
    print("Training Random Forest...")
    rf.fit(X_train, y_train)

    xgb = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, objective="multi:softprob",
                        num_class=3, eval_metric="mlogloss", tree_method="hist",
                        random_state=SEED, n_jobs=-1)
    print("Training XGBoost...")
    xgb.fit(X_train, y_train, sample_weight=compute_sample_weight(class_weight="balanced", y=y_train))

    results = {"Random Forest": evaluate(rf, X_test, y_test), "XGBoost": evaluate(xgb, X_test, y_test)}
    for name, res in results.items():
        print(f"\n{name} accuracy: {res['accuracy'] * 100:.2f}%\n{res['text_report']}")
        print("Top features:", res["top_features"])

    plot_results(results, assets_dir)
    metrics = {"split": split_info}
    for name, res in results.items():
        metrics[name] = {
            "accuracy": round(res["accuracy"], 4),
            "macro_f1": round(res["report"]["macro avg"]["f1-score"], 4),
            "per_class": {c: {m: round(res["report"][c][m], 4) for m in ("precision", "recall", "f1-score")}
                          for c in CLASS_NAMES},
            "roc_auc": {CLASS_NAMES[k]: round(res["roc"][k][2], 4) for k in range(3)},
            "confusion_matrix": res["confusion_matrix"].tolist(),
            "top_10_features": [[n, round(v, 4)] for n, v in res["top_features"]],
        }
    (assets_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    joblib.dump(rf, models_dir / "random_forest_3classes.joblib")
    xgb.save_model(str(models_dir / "xgboost_3classes.json"))
    joblib.dump(imputer, models_dir / "clinical_imputer.joblib")
    print(f"\nSaved models to {models_dir} and metrics/figures to {assets_dir}")


if __name__ == "__main__":
    main()

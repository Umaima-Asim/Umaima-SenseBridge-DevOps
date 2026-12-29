r"""Packet 5: train and compare KNN and Decision Tree classifiers on landmark features.

Run from the project root:
    .venv312\Scripts\python.exe scripts\train_classifiers.py

Reads:  models/landmarks.csv
Writes: models/sign_model.joblib     (best model + label order, loaded by Deaf Mode)
        reports/confusion_knn.png
        reports/confusion_dt.png
        reports/classifier_metrics.md

Method:
- Stratified 80/20 split, random_state=42.
- Hyperparameters are chosen with 5-fold stratified CV on the 80% training split only.
- The 20% test split is used once per model, for the final numbers.
- The "best" model is chosen by CV accuracy on the training split, not by test accuracy.
"""

import logging
import math
import sys
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LANDMARKS_CSV = PROJECT_ROOT / "models" / "landmarks.csv"
MODEL_OUT = PROJECT_ROOT / "models" / "sign_model.joblib"
REPORT_OUT = PROJECT_ROOT / "reports" / "classifier_metrics.md"
CONFUSION_KNN = PROJECT_ROOT / "reports" / "confusion_knn.png"
CONFUSION_DT = PROJECT_ROOT / "reports" / "confusion_dt.png"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
K_GRID = [5, 7, 9]  # k=1 gives every frame 100% confidence, so the live unclear threshold never fires
DEPTH_GRID = [5, 10, 15, None]
FEATURE_COLS = [f"f{i}" for i in range(63)]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train_classifiers")


def load_data():
    if not LANDMARKS_CSV.exists():
        sys.exit(f"Missing {LANDMARKS_CSV}. Run scripts\\extract_landmarks.py first.")
    df = pd.read_csv(LANDMARKS_CSV)
    missing = [c for c in FEATURE_COLS + ["label"] if c not in df.columns]
    if missing:
        sys.exit(f"landmarks.csv is missing columns: {missing[:5]}...")
    before = len(df)
    df = df.dropna(subset=FEATURE_COLS + ["label"])
    dropped = before - len(df)
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y = df["label"].astype(str).to_numpy()
    return X, y, dropped


def evaluate(name, model, X_test, y_test, labels):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, average="macro", zero_division=0
    )
    per_class = classification_report(
        y_test, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return {"name": name, "y_pred": y_pred, "accuracy": acc, "precision": p,
            "recall": r, "f1": f1, "per_class": per_class}


def save_confusion(y_true, y_pred, labels, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels, ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cv_table(search, param_name):
    res = search.cv_results_
    rows = []
    for mean, std, params in zip(res["mean_test_score"], res["std_test_score"], res["params"]):
        value = params[param_name] if param_name in params else params[param_name.split("__")[-1]]
        rows.append((value, mean, std))
    return rows


def fmt(x):
    return f"{x:.4f}"


def main():
    X, y, dropped = load_data()
    labels = sorted(np.unique(y).tolist())
    log.info("Loaded %d rows (%d dropped for NaN), %d classes: %s", len(X), dropped, len(labels), labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    log.info("Train %d rows, test %d rows", len(X_train), len(X_test))
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    knn_pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    knn_search = GridSearchCV(
        knn_pipe, {"knn__n_neighbors": K_GRID}, cv=cv, scoring="accuracy", n_jobs=-1
    )
    knn_search.fit(X_train, y_train)
    log.info("KNN best params %s, CV accuracy %.4f", knn_search.best_params_, knn_search.best_score_)

    dt_search = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"max_depth": DEPTH_GRID}, cv=cv, scoring="accuracy", n_jobs=-1,
    )
    dt_search.fit(X_train, y_train)
    log.info("Decision Tree best params %s, CV accuracy %.4f", dt_search.best_params_, dt_search.best_score_)

    knn_res = evaluate("KNN", knn_search.best_estimator_, X_test, y_test, labels)
    dt_res = evaluate("Decision Tree", dt_search.best_estimator_, X_test, y_test, labels)

    save_confusion(y_test, knn_res["y_pred"], labels,
                   "KNN confusion matrix (test split)", CONFUSION_KNN)
    save_confusion(y_test, dt_res["y_pred"], labels,
                   "Decision Tree confusion matrix (test split)", CONFUSION_DT)

    # Choose by CV accuracy on the training split. Ties go to KNN.
    if dt_search.best_score_ > knn_search.best_score_:
        best_search, best_res = dt_search, dt_res
        best_param = {"max_depth": dt_search.best_params_["max_depth"]}
    else:
        best_search, best_res = knn_search, knn_res
        best_param = {"n_neighbors": knn_search.best_params_["knn__n_neighbors"]}

    bundle = {
        "model": best_search.best_estimator_,
        "name": best_res["name"],
        "labels": labels,
        "feature_cols": FEATURE_COLS,
        "best_params": best_param,
        "random_state": RANDOM_STATE,
    }
    joblib.dump(bundle, MODEL_OUT)
    log.info("Saved best model (%s) to %s", best_res["name"], MODEL_OUT)

    write_report(X, y, labels, dropped, knn_search, dt_search, knn_res, dt_res, best_res["name"])
    log.info("Report written to %s", REPORT_OUT)


def write_report(X, y, labels, dropped, knn_search, dt_search, knn_res, dt_res, chosen):
    counts = pd.Series(y).value_counts().sort_index()
    lines = [
        "# Classifier metrics (Packet 5)",
        "",
        f"Generated: {datetime.now():%d %b %Y %H:%M}",
        f"Data: `models/landmarks.csv`, {len(y)} samples (dropped {dropped} with NaN), "
        f"{len(labels)} letters.",
        f"Split: stratified 80/20, random_state={RANDOM_STATE}. Train {len(y) - math.ceil(TEST_SIZE * len(y))} / "
        f"test {math.ceil(TEST_SIZE * len(y))}.",
        f"Tuning: {CV_FOLDS}-fold stratified CV on the training split only.",
        "",
        "**Limitation:** the Kaggle dataset has no person IDs, so a person-level split is not possible. "
        "Images from the same signer may appear in both train and test, which can make the numbers optimistic. "
        "Live accuracy on new signers is measured separately in `reports/live_test.md`.",
        "",
        "## Samples per letter",
        "",
        "| Letter | Samples |",
        "|---|---:|",
    ]
    lines += [f"| {k} | {v} |" for k, v in counts.items()]

    lines += [
        "",
        "## Model comparison (test split, 20%)",
        "",
        "| Model | Best hyperparameter | CV accuracy (train) | Test accuracy | Macro precision | Macro recall | Macro F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| KNN (scaled) | k = {knn_search.best_params_['knn__n_neighbors']} | {fmt(knn_search.best_score_)} | "
        f"{fmt(knn_res['accuracy'])} | {fmt(knn_res['precision'])} | {fmt(knn_res['recall'])} | {fmt(knn_res['f1'])} |",
        f"| Decision Tree | max_depth = {dt_search.best_params_['max_depth']} | {fmt(dt_search.best_score_)} | "
        f"{fmt(dt_res['accuracy'])} | {fmt(dt_res['precision'])} | {fmt(dt_res['recall'])} | {fmt(dt_res['f1'])} |",
        "",
        f"**Chosen model: {chosen}** (highest CV accuracy on the training split). Saved to `models/sign_model.joblib`.",
        "",
        "## Hyperparameter search (CV accuracy on training split)",
        "",
        "| KNN k | Mean CV accuracy | Std |",
        "|---:|---:|---:|",
    ]
    lines += [f"| {v} | {fmt(m)} | {fmt(s)} |" for v, m, s in cv_table(knn_search, "knn__n_neighbors")]
    lines += ["", "| Decision Tree max_depth | Mean CV accuracy | Std |", "|---:|---:|---:|"]
    lines += [f"| {v} | {fmt(m)} | {fmt(s)} |" for v, m, s in cv_table(dt_search, "max_depth")]

    for res in (knn_res, dt_res):
        lines += [
            "",
            f"## Per-letter results: {res['name']} (test split)",
            "",
            "| Letter | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
        for letter in labels:
            r = res["per_class"][letter]
            lines.append(f"| {letter} | {fmt(r['precision'])} | {fmt(r['recall'])} | "
                         f"{fmt(r['f1-score'])} | {int(r['support'])} |")

    lines += [
        "",
        "## Confusion matrices",
        "",
        "- `reports/confusion_knn.png`",
        "- `reports/confusion_dt.png`",
        "",
    ]
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

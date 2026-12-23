"""Standalone prediction on original and selected anonymized PRTI-GH data.

Each dataset has its own fitted preprocessing and models. The same stratified
row indices make the comparisons paired without crossing fitted models.
The fixed anonymized release was constructed before this split using sensitive
attributes, including the evaluated targets; its test results are descriptive, not a
strictly independent estimate for new patients.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from mo_obam.prti_data import DEFAULT_PRTI_SOURCE, PRTIDataAdapter, PRTI_NUMERIC_QIDS, PRTI_QIDS


ROOT = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = ROOT / "my_results/prti-grid-k5-30-c2-20-p100-i100-v1-results.zip"
DEFAULT_OUTPUT = ROOT / "outputs/prti/mortality_ml"
TARGET = "mortality"
POSITIVE = "Died"
TARGET_LABELS = {
    "mortality": ("Died", "Survived"),
    "sufferedMultipleInjuries": ("Yes", "No"),
    "headInjuriesSuffered": ("Yes", "No"),
}
TARGET_SLUGS = {
    "mortality": "mortality",
    "sufferedMultipleInjuries": "multiple_injuries",
    "headInjuriesSuffered": "head_injury",
}


def display_model_name(name: str) -> str:
    return "Histogram Gradient Boosting" if name == "Hist Gradient Boosting" else name
CLINICAL_FIELDS = (
    "totalGcs", "heartRateBpm", "systolicRange", "diastolicRange",
    "temperatureDegreeCelsius", "oxygenSaturation",
)
HEAD_PRESENTATION_FIELDS = tuple(field for field in CLINICAL_FIELDS if field != "totalGcs")
HEAD_EXCLUDED_QIDS = ("carSeatBeltUse", "presenceOfSupervisionsRoadGuideF")
HEAD_UNIFORM_QIDS = tuple(column for column in PRTI_QIDS if column not in HEAD_EXCLUDED_QIDS)
HEAD_UNIFORM_PREDICTORS = (*HEAD_UNIFORM_QIDS, *HEAD_PRESENTATION_FIELDS)
NUMERIC_PREDICTORS = frozenset((*PRTI_NUMERIC_QIDS, *CLINICAL_FIELDS))
QID_SUBSETS = {
    "Demographics + road user (3)": ("childsAge", "sexOfTheChild", "typeOfRoadUser"),
    "Crash context (5)": (
        "childsAge", "sexOfTheChild", "typeOfRoadUser", "crashType", "mechanismOfInjury",
    ),
    "Crash + access (8)": (
        "childsAge", "sexOfTheChild", "typeOfRoadUser", "crashType", "mechanismOfInjury",
        "region", "modePrehospitalTransport", "perceivedSpeeding",
    ),
    "Crash + road context (12)": (
        "childsAge", "sexOfTheChild", "typeOfRoadUser", "crashType", "mechanismOfInjury",
        "region", "modePrehospitalTransport", "perceivedSpeeding", "weatherSeason",
        "typeOfRoad", "natureOfRoad", "circumstancesOfInjury",
    ),
    "Geography + care site (5)": (
        "zonesGhana", "region", "district", "remotenessCommunity", "a3Hospital",
    ),
    "All QIDs (29)": PRTI_QIDS,
}


def validate_qid_subsets(subsets: dict[str, tuple[str, ...]]) -> None:
    for name, columns in subsets.items():
        if not columns or len(columns) != len(set(columns)) or set(columns) - set(PRTI_QIDS):
            raise ValueError(f"Invalid QID subset: {name}")


def hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_frames(archive: Path) -> tuple[dict[str, pd.DataFrame], str]:
    original = PRTIDataAdapter().load_source()
    with ZipFile(archive) as source:
        matches = [name for name in source.namelist() if name.endswith("/prti_anonymized_final.csv")]
        if len(matches) != 1:
            raise ValueError(f"Expected one final anonymized CSV in {archive}; found {len(matches)}")
        with source.open(matches[0]) as member:
            anonymized = pd.read_csv(member)
    if original.shape != anonymized.shape or list(original.columns) != list(anonymized.columns):
        raise ValueError("Original and anonymized dataset schemas differ")
    for label, frame in (("original", original), ("anonymized", anonymized)):
        if frame[TARGET].isna().any() or set(frame[TARGET]) != {"Died", "Survived"}:
            raise ValueError(f"Unexpected mortality labels in {label}")
    sensitive_columns = [column for column in original if column not in PRTI_QIDS]
    misaligned = []
    for column in sensitive_columns:
        before = original[column].reset_index(drop=True)
        after = anonymized[column].reset_index(drop=True)
        same = (before.astype("string") == after.astype("string")).fillna(False)
        if not bool((same | (before.isna() & after.isna())).all()):
            misaligned.append(column)
    if misaligned:
        raise ValueError(f"Unchanged sensitive attributes are not row-aligned: {misaligned}")
    return {"original": original, "anonymized": anonymized}, matches[0]


def predictors(
    frame: pd.DataFrame, columns: tuple[str, ...],
    zero_vitals_missing: bool = False,
) -> pd.DataFrame:
    """Normalize source blanks; all fitted imputation and encoding happen in CV."""
    x = frame.loc[:, columns].copy()
    for column in columns:
        if column in NUMERIC_PREDICTORS:
            x[column] = pd.to_numeric(x[column], errors="raise")
            if zero_vitals_missing and column in CLINICAL_FIELDS and column != "totalGcs":
                x[column] = x[column].mask(x[column].eq(0))
        else:
            x[column] = x[column].astype("string").str.strip().replace("", pd.NA).fillna("<MISSING>").astype(str)
    return x


def preprocessing(columns: tuple[str, ...]) -> ColumnTransformer:
    numeric = [name for name in columns if name in NUMERIC_PREDICTORS]
    categorical = [name for name in columns if name not in NUMERIC_PREDICTORS]
    return ColumnTransformer(
        [
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        sparse_threshold=0,
    )


def models(seed: int) -> dict[str, tuple[object, dict[str, list[object]]]]:
    return {
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=seed), {"model__max_depth": [3, 6], "model__min_samples_leaf": [5, 15]}),
        "Logistic Regression": (LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed), {"model__C": [0.1, 1.0]}),
        "Gaussian Naive Bayes": (GaussianNB(), {"model__var_smoothing": [1e-8, 1e-4]}),
        "MLP": (MLPClassifier(hidden_layer_sizes=(16,), alpha=1.0, max_iter=400, random_state=seed), {"model__alpha": [0.1, 1.0]}),
        "Random Forest": (RandomForestClassifier(n_estimators=150, class_weight="balanced_subsample", random_state=seed, n_jobs=1), {"model__min_samples_leaf": [2, 5]}),
        "SVM": (SVC(class_weight="balanced", probability=True, random_state=seed), {"model__C": [0.1, 1.0]}),
    }


def improvement_models(seed: int) -> dict[str, tuple[object, dict[str, list[object]]]]:
    """Small predeclared search on the training folds; preserves RF as control."""
    return {
        "Random Forest": models(seed)["Random Forest"],
        "Extra Trees": (
            ExtraTreesClassifier(n_estimators=150, class_weight="balanced", random_state=seed, n_jobs=1),
            {"model__min_samples_leaf": [2, 5]},
        ),
        "Hist Gradient Boosting": (
            HistGradientBoostingClassifier(
                class_weight="balanced", max_iter=120, max_leaf_nodes=7,
                l2_regularization=1.0, early_stopping=False, random_state=seed,
            ),
            {"model__learning_rate": [0.03, 0.1], "model__min_samples_leaf": [10, 25]},
        ),
    }


def head_uniform_models(seed: int) -> dict[str, tuple[object, dict[str, list[object]]]]:
    """All head-injury model types with one common predictor configuration."""
    return {**models(seed), "Hist Gradient Boosting": improvement_models(seed)["Hist Gradient Boosting"]}


def training_cv_f1_threshold(y_train: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Choose a decision threshold using training-fold predictions only."""
    precision, recall, thresholds = precision_recall_curve(y_train, scores)
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(thresholds, dtype=float),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    best = np.flatnonzero(np.isclose(f1, f1.max()))
    return float(thresholds[best[-1]]), float(f1[best[-1]])


def pattern_rate_scores(
    x_fit: pd.DataFrame, y_fit: np.ndarray, x_validation: pd.DataFrame
) -> np.ndarray:
    """Estimate exact QID-pattern death rates from the current fit fold only."""
    fit_keys = pd.util.hash_pandas_object(x_fit, index=False).to_numpy()
    validation_keys = pd.util.hash_pandas_object(x_validation, index=False).to_numpy()
    counts = pd.DataFrame({"key": fit_keys, "death": y_fit}).groupby("key")["death"].agg(["sum", "count"])
    rates = (counts["sum"] + 1) / (counts["count"] + 2)
    fallback = (int(y_fit.sum()) + 1) / (len(y_fit) + 2)
    return pd.Series(validation_keys).map(rates).fillna(fallback).to_numpy(dtype=float)


def high_missing_qids(fit_frame: pd.DataFrame) -> tuple[str, ...]:
    """Identify QIDs over 50% missing using the current fit fold only."""
    excluded = []
    for column in PRTI_QIDS:
        series = fit_frame[column]
        missing = series.isna()
        if column not in PRTI_NUMERIC_QIDS:
            missing = missing | series.astype("string").str.strip().eq("").fillna(False)
        if float(missing.mean()) > 0.5:
            excluded.append(column)
    return tuple(excluded)


def run_training_study(
    frames: dict[str, pd.DataFrame], train_idx: np.ndarray, output: Path,
    seed: int, archive: Path, member: str, improvement: bool = False,
    clinical: bool = False, target: str = TARGET,
) -> None:
    """Repeated nested CV on the training 70%; never scores the held-out 30%."""
    study_models = improvement_models(seed) if improvement else {
        name: models(seed)[name] for name in ("Logistic Regression", "Random Forest", "SVM")
    }
    if clinical:
        clinical_fields = HEAD_PRESENTATION_FIELDS if target == "headInjuriesSuffered" else CLINICAL_FIELDS
        study_models = {
            "Logistic Regression": models(seed)["Logistic Regression"],
            "Random Forest": models(seed)["Random Forest"],
            "Hist Gradient Boosting": improvement_models(seed)["Hist Gradient Boosting"],
        }
        predictor_set_names = ("Clinical only", "Reduced QIDs + Clinical")
    else:
        predictor_set_names = ("Reduced QIDs",) if improvement else ("29 QIDs", "Reduced QIDs")
    positive = TARGET_LABELS[target][0]
    training_y = (frames["original"].iloc[train_idx][target] == positive).astype(int).to_numpy()
    outer = RepeatedStratifiedKFold(n_splits=3, n_repeats=3, random_state=seed)
    folds = list(outer.split(np.zeros(len(train_idx)), training_y))
    rows: list[dict[str, object]] = []
    excluded_by_dataset_and_fold: dict[str, list[list[str]]] = {}
    for dataset, frame in frames.items():
        training_frame = frame.iloc[train_idx].reset_index(drop=True)
        y = (training_frame[target] == positive).astype(int).to_numpy()
        excluded_by_dataset_and_fold[dataset] = []
        for set_name in predictor_set_names:
            fold_inputs = []
            for iteration, (fit_idx, validation_idx) in enumerate(folds):
                fit_frame = training_frame.iloc[fit_idx]
                validation_frame = training_frame.iloc[validation_idx]
                reduced = "Reduced QIDs" in set_name
                excluded = high_missing_qids(fit_frame) if reduced else ()
                qid_columns = tuple(column for column in PRTI_QIDS if column not in excluded)
                if set_name == "Clinical only":
                    columns = clinical_fields
                elif clinical:
                    columns = (*qid_columns, *clinical_fields)
                else:
                    columns = qid_columns
                fold_inputs.append((
                    iteration, fit_idx, validation_idx, columns, excluded,
                    predictors(fit_frame, columns, zero_vitals_missing=clinical),
                    predictors(validation_frame, columns, zero_vitals_missing=clinical),
                ))
                if reduced:
                    excluded_by_dataset_and_fold[dataset].append(list(excluded))
            for model_name in (*study_models, *(("Pattern-rate baseline",) if dataset == "anonymized" and not clinical else ())):
                for iteration, fit_idx, validation_idx, columns, excluded, x_fit, x_validation in fold_inputs:
                    y_fit, y_validation = y[fit_idx], y[validation_idx]
                    if model_name == "Pattern-rate baseline":
                        scores = pattern_rate_scores(x_fit, y_fit, x_validation)
                        parameters = "laplace=1"
                    else:
                        estimator, grid = study_models[model_name]
                        pipeline = Pipeline([("prep", preprocessing(columns)), ("model", estimator)])
                        inner = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed + iteration)
                        search = GridSearchCV(
                            pipeline, grid, scoring="average_precision", cv=inner,
                            refit=True, n_jobs=1,
                        )
                        search.fit(x_fit, y_fit)
                        scores = search.best_estimator_.predict_proba(x_validation)[:, 1]
                        parameters = json.dumps(search.best_params_, sort_keys=True)
                    rows.append({
                        "dataset": dataset, "predictor_set": set_name,
                        "n_predictors": len(columns),
                        "excluded_qids": json.dumps(excluded),
                        "model": model_name, "repeat": iteration // 3 + 1,
                        "fold": iteration % 3 + 1,
                        "fit_n": len(fit_idx),
                        ("fit_deaths" if target == TARGET else "fit_positives"): int(y_fit.sum()),
                        "validation_n": len(validation_idx),
                        ("validation_deaths" if target == TARGET else "validation_positives"): int(y_validation.sum()),
                        "average_precision": average_precision_score(y_validation, scores),
                        "roc_auc": roc_auc_score(y_validation, scores),
                        "validation_prevalence": float(y_validation.mean()),
                        "selected_parameters": parameters,
                    })
                print(f"Training CV: {dataset:10s} {set_name:7s} {model_name}", flush=True)
        print(f"Outer-fit missingness exclusions for {dataset}: {excluded_by_dataset_and_fold[dataset]}", flush=True)
    details = pd.DataFrame(rows)
    details.to_csv(output / "training_cv_folds.csv", index=False)
    summary = (
        details.groupby(["dataset", "predictor_set", "model"], sort=False)
        .agg(
            folds=("average_precision", "size"),
            mean_ap=("average_precision", "mean"),
            sd_ap=("average_precision", "std"),
            mean_auroc=("roc_auc", "mean"),
            mean_validation_prevalence=("validation_prevalence", "mean"),
        ).reset_index()
    )
    summary.to_csv(output / "training_cv_summary.csv", index=False)
    save_training_cv_figure(summary, output)
    metadata = {
        "protocol": "training-only repeated nested cross-validation; 30% ML test rows unused",
        "study_kind": (
            "separate presentation-time clinical feature experiment" if clinical else
            "focused improvement search" if improvement else
            "baseline predictor and model comparison"
        ),
        "outer_cv": "3 stratified folds x 3 repeats",
        "inner_cv": "2 stratified folds; model hyperparameters selected by average precision",
        "seed": seed, "training_rows": len(train_idx),
        "target": target, "positive_class": positive,
        ("training_deaths" if target == TARGET else "training_positives"): int(training_y.sum()),
        "predictor_sets": list(predictor_set_names),
        "missingness_rule": "Within each outer fit fold and dataset separately, omit QIDs with more than 50% missing or blank values; no validation features or targets used.",
        "excluded_qids_by_dataset_and_outer_fold": excluded_by_dataset_and_fold,
        "models": list(study_models),
        "clinical_fields": list(clinical_fields) if clinical else [],
        "zero_vital_values_to_missing": clinical,
        "clinical_timing_assumption": "Presentation measurements in related study; exact workbook timing relative to target assessment is unverified." if clinical else None,
        "pattern_rate_baseline": "anonymized only; Laplace-smoothed exact QID pattern rates fitted on each outer fit fold",
        "source_original_sha256": hash_file(DEFAULT_PRTI_SOURCE),
        "source_anonymized_archive_sha256": hash_file(archive),
        "archive_member": member,
        "anonymized_upstream_caveat": f"Release generation used the full cohort and sensitive attributes, including {target}, before the ML split.",
        "interpretation": "Fold SD is descriptive, not a confidence interval; no final test performance claim from this study.",
    }
    (output / "training_cv_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved training-only study to {output}")


def save_training_cv_figure(summary: pd.DataFrame, output: Path) -> None:
    """Render the aggregate training-study chart without fitting any models."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, dataset in zip(axes, ("original", "anonymized")):
        subset = summary[summary.dataset == dataset]
        labels = [f"{display_model_name(row.model)}\n{row.predictor_set}" for row in subset.itertuples()]
        ax.bar(range(len(subset)), subset.mean_ap, yerr=subset.sd_ap, capsize=3, color="#1565c0" if dataset == "original" else "#d65f0e")
        ax.axhline(subset.mean_validation_prevalence.mean(), linestyle="--", color="gray")
        ax.set_xticks(range(len(subset)), labels, rotation=55, ha="right", fontsize=8)
        ax.set(title=dataset, ylabel="Training CV average precision")
    figure.tight_layout()
    figure.savefig(output / "training_cv_average_precision.png", dpi=150)
    plt.close(figure)


def run_qid_subset_study(
    frames: dict[str, pd.DataFrame], train_idx: np.ndarray, output: Path,
    seed: int, archive: Path, member: str,
) -> None:
    """Compare prespecified research QID sets without using the 30% test rows."""
    validate_qid_subsets(QID_SUBSETS)
    y_train = (frames["original"].iloc[train_idx][TARGET] == POSITIVE).astype(int).to_numpy()
    outer = RepeatedStratifiedKFold(n_splits=3, n_repeats=3, random_state=seed)
    folds = list(outer.split(np.zeros(len(train_idx)), y_train))
    choices = {name: models(seed)[name] for name in ("Logistic Regression", "Random Forest")}
    rows: list[dict[str, object]] = []
    patterns: list[dict[str, object]] = []
    for dataset, frame in frames.items():
        training_frame = frame.iloc[train_idx].reset_index(drop=True)
        y = (training_frame[TARGET] == POSITIVE).astype(int).to_numpy()
        for set_name, columns in QID_SUBSETS.items():
            x = predictors(training_frame, columns)
            patterns.append({
                "dataset": dataset, "predictor_set": set_name,
                "n_predictors": len(columns),
                "training_unique_patterns": int(x.drop_duplicates().shape[0]),
                "training_rows": len(x),
            })
            for model_name in (*choices, *(("Pattern-rate baseline",) if dataset == "anonymized" else ())):
                for iteration, (fit_idx, validation_idx) in enumerate(folds):
                    x_fit, x_validation = x.iloc[fit_idx], x.iloc[validation_idx]
                    y_fit, y_validation = y[fit_idx], y[validation_idx]
                    if model_name == "Pattern-rate baseline":
                        scores = pattern_rate_scores(x_fit, y_fit, x_validation)
                        parameters = "laplace=1"
                    else:
                        estimator, grid = choices[model_name]
                        pipeline = Pipeline([("prep", preprocessing(columns)), ("model", estimator)])
                        inner = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed + iteration)
                        search = GridSearchCV(
                            pipeline, grid, scoring="average_precision", cv=inner,
                            refit=True, n_jobs=1,
                        )
                        search.fit(x_fit, y_fit)
                        scores = search.best_estimator_.predict_proba(x_validation)[:, 1]
                        parameters = json.dumps(search.best_params_, sort_keys=True)
                    rows.append({
                        "dataset": dataset, "predictor_set": set_name,
                        "n_predictors": len(columns), "model": model_name,
                        "repeat": iteration // 3 + 1, "fold": iteration % 3 + 1,
                        "fit_n": len(fit_idx), "fit_deaths": int(y_fit.sum()),
                        "validation_n": len(validation_idx),
                        "validation_deaths": int(y_validation.sum()),
                        "average_precision": average_precision_score(y_validation, scores),
                        "roc_auc": roc_auc_score(y_validation, scores),
                        "validation_prevalence": float(y_validation.mean()),
                        "selected_parameters": parameters,
                    })
                print(f"QID subset CV: {dataset:10s} {set_name:28s} {model_name}", flush=True)
    details = pd.DataFrame(rows)
    details.to_csv(output / "qid_subset_cv_folds.csv", index=False)
    pattern_frame = pd.DataFrame(patterns)
    pattern_frame.to_csv(output / "qid_subset_patterns.csv", index=False)
    summary = (
        details.groupby(["dataset", "predictor_set", "n_predictors", "model"], sort=False)
        .agg(
            folds=("average_precision", "size"), mean_ap=("average_precision", "mean"),
            sd_ap=("average_precision", "std"), mean_auroc=("roc_auc", "mean"),
            mean_validation_prevalence=("validation_prevalence", "mean"),
        ).reset_index()
    ).merge(pattern_frame, on=["dataset", "predictor_set", "n_predictors"])
    summary.to_csv(output / "qid_subset_cv_summary.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    for ax, dataset in zip(axes, frames):
        subset = summary[summary.dataset == dataset]
        for offset, model_name in enumerate(choices):
            values = subset[subset.model == model_name].set_index("predictor_set")
            positions = np.arange(len(QID_SUBSETS)) + (offset - 0.5) * 0.36
            ax.bar(positions, values.loc[list(QID_SUBSETS), "mean_ap"], width=0.36, label=model_name)
        ax.axhline(float(subset.mean_validation_prevalence.mean()), linestyle="--", color="gray", label="Death prevalence")
        ax.set_xticks(np.arange(len(QID_SUBSETS)), [f"{name}\n{len(columns)} QIDs" for name, columns in QID_SUBSETS.items()], rotation=40, ha="right", fontsize=8)
        ax.set(title=dataset, ylabel="Mean validation average precision")
        ax.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "qid_subset_average_precision.png", dpi=150)
    plt.close(figure)
    metadata = {
        "protocol": "Prespecified QID subsets; training-only repeated nested cross-validation; 30% ML test rows unused",
        "outer_cv": "3 stratified folds x 3 repeats", "inner_cv": "2 stratified folds; hyperparameters selected by average precision",
        "seed": seed, "training_rows": len(train_idx), "training_deaths": int(y_train.sum()),
        "qid_subsets": {name: list(columns) for name, columns in QID_SUBSETS.items()},
        "missingness": "Categorical missing is an explicit category; numeric imputation is fitted inside each inner/outer training fold. No feature screening.",
        "models": list(choices), "pattern_rate_baseline": "Anonymized only; fitted separately on each outer fit fold",
        "source_original_sha256": hash_file(DEFAULT_PRTI_SOURCE),
        "source_anonymized_archive_sha256": hash_file(archive), "archive_member": member,
        "anonymized_upstream_caveat": "Release generation used the full cohort and sensitive attributes, including mortality, before the ML split.",
        "interpretation": "Exploratory comparisons across correlated folds; fold SD is not a confidence interval. These subsets were selected by research theme, not test outcomes.",
    }
    (output / "qid_subset_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved QID subset study to {output}")


def evaluate_one(
    frame: pd.DataFrame,
    name: str,
    columns: tuple[str, ...],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
    quick: bool,
    threshold_mode: str,
    choices_override: dict[str, tuple[object, dict[str, list[object]]]] | None = None,
    zero_vitals_missing: bool = False,
    target: str = TARGET,
    positive: str = POSITIVE,
) -> tuple[list[dict], dict[str, dict]]:
    x = predictors(frame, columns, zero_vitals_missing=zero_vitals_missing)
    y = (frame[target] == positive).astype(int).to_numpy()
    x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    choices = choices_override if choices_override is not None else models(seed)
    if quick:
        choices = {"Logistic Regression": choices["Logistic Regression"]}
    results, curves = [], {}
    for model_name, (estimator, grid) in choices.items():
        pipeline = Pipeline([("prep", preprocessing(columns)), ("model", estimator)])
        search = GridSearchCV(pipeline, grid, scoring="average_precision", cv=cv, refit=True, n_jobs=1)
        search.fit(x_train, y_train)
        fitted = search.best_estimator_
        scores = fitted.predict_proba(x_test)[:, 1]
        threshold, training_cv_f1 = None, np.nan
        if threshold_mode == "cv-f1":
            training_scores = cross_val_predict(
                fitted, x_train, y_train, cv=cv, method="predict_proba", n_jobs=1
            )[:, 1]
            threshold, training_cv_f1 = training_cv_f1_threshold(y_train, training_scores)
            predictions = (scores >= threshold).astype(int)
        else:
            predictions = fitted.predict(x_test)
        tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
        results.append({
            "dataset": name, "model": model_name, "train_n": len(train_idx), "test_n": len(test_idx),
            ("train_deaths" if target == TARGET else "train_positives"): int(y_train.sum()),
            ("test_deaths" if target == TARGET else "test_positives"): int(y_test.sum()),
            "cv_average_precision": search.best_score_, "best_parameters": json.dumps(search.best_params_, sort_keys=True),
            "threshold_mode": threshold_mode, "decision_threshold": threshold,
            "training_cv_f1_at_threshold": training_cv_f1,
            "roc_auc": roc_auc_score(y_test, scores), "average_precision": average_precision_score(y_test, scores),
            "accuracy": accuracy_score(y_test, predictions),
            "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        })
        fpr, tpr, _ = roc_curve(y_test, scores)
        pr_recall, pr_precision, _ = precision_recall_curve(y_test, scores)
        curves[model_name] = {"fpr": fpr, "tpr": tpr, "pr_recall": pr_recall, "pr_precision": pr_precision, "cm": [[tn, fp], [fn, tp]]}
        print(f"{name:10s} {model_name:21s} AUROC={results[-1]['roc_auc']:.3f} AP={results[-1]['average_precision']:.3f} F1={results[-1]['f1']:.3f}", flush=True)
    baseline = DummyClassifier(strategy="prior").fit(x_train, y_train)
    baseline_scores = baseline.predict_proba(x_test)[:, 1]
    baseline_predictions = baseline.predict(x_test)
    baseline_tn, baseline_fp, baseline_fn, baseline_tp = confusion_matrix(
        y_test, baseline_predictions, labels=[0, 1]
    ).ravel()
    results.append({
        "dataset": name, "model": "Prevalence baseline", "train_n": len(train_idx), "test_n": len(test_idx),
        ("train_deaths" if target == TARGET else "train_positives"): int(y_train.sum()),
        ("test_deaths" if target == TARGET else "test_positives"): int(y_test.sum()),
        "cv_average_precision": np.nan,
        "best_parameters": "{}", "threshold_mode": "prior", "decision_threshold": np.nan,
        "training_cv_f1_at_threshold": np.nan, "roc_auc": roc_auc_score(y_test, baseline_scores),
        "average_precision": average_precision_score(y_test, baseline_scores),
        "accuracy": accuracy_score(y_test, baseline_predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, baseline_predictions),
        "precision": precision_score(y_test, baseline_predictions, zero_division=0),
        "recall": recall_score(y_test, baseline_predictions, zero_division=0),
        "f1": f1_score(y_test, baseline_predictions, zero_division=0),
        "tn": int(baseline_tn), "fp": int(baseline_fp),
        "fn": int(baseline_fn), "tp": int(baseline_tp),
    })
    selected = max(results[:-1], key=lambda row: row["cv_average_precision"])["model"]
    for row in results:
        row["selected_by_training_cv"] = row["model"] == selected
    return results, curves


def save_figures(
    curves: dict[str, dict], results: pd.DataFrame, output: Path,
    target: str = TARGET, positive: str = POSITIVE,
) -> None:
    model_names = [name for name in curves["original"]]
    count_column = "test_deaths" if target == TARGET else "test_positives"
    negative = TARGET_LABELS[target][1]
    for kind, xlabel, ylabel, key_x, key_y in (
        ("roc", "False positive rate", "True positive rate", "fpr", "tpr"),
        ("precision_recall", "Recall", "Precision", "pr_recall", "pr_precision"),
    ):
        ncols = min(3, len(model_names))
        nrows = (len(model_names) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows), squeeze=False)
        for ax, model_name in zip(axes.flat, model_names):
            for dataset, color in (("original", "#1565c0"), ("anonymized", "#d65f0e")):
                values = curves[dataset][model_name]
                metric = "roc_auc" if kind == "roc" else "average_precision"
                score = results.loc[(results.dataset == dataset) & (results.model == model_name), metric].iloc[0]
                ax.plot(values[key_x], values[key_y], color=color, label=f"{dataset}: {score:.3f}")
            ax.plot([0, 1], [0, 1] if kind == "roc" else [results[count_column].iloc[0] / results.test_n.iloc[0]] * 2, color="gray", linestyle="--", linewidth=0.7)
            ax.set(title=display_model_name(model_name), xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1))
            ax.legend(fontsize=8)
        for ax in list(axes.flat)[len(model_names):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(output / f"{kind}_curves.png", dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, len(model_names), figsize=(3.5 * len(model_names), 7), squeeze=False)
    for row, dataset in enumerate(("original", "anonymized")):
        for col, model_name in enumerate(model_names):
            ConfusionMatrixDisplay(np.asarray(curves[dataset][model_name]["cm"]), display_labels=[negative, positive]).plot(ax=axes[row, col], colorbar=False, cmap="Blues", values_format="d")
            axes[row, col].set_title(f"{dataset}\n{display_model_name(model_name)}", fontsize=10)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrices.png", dpi=150)
    plt.close(fig)
    comparison = results[results.model != "Prevalence baseline"].pivot(index="model", columns="dataset", values="average_precision")
    comparison.index = comparison.index.map(display_model_name)
    ax = comparison.plot.bar(figsize=(10, 5), color=["#d65f0e", "#1565c0"])
    ax.axhline(results[count_column].iloc[0] / results.test_n.iloc[0], color="gray", linestyle="--", label="Test prevalence")
    title = {"mortality": "mortality", "sufferedMultipleInjuries": "multiple injuries", "headInjuriesSuffered": "head injury"}[target]
    ax.set(ylabel="Average precision", xlabel="", ylim=(0, 1), title=f"Held-out {title} prediction")
    ax.legend()
    ax.figure.tight_layout()
    ax.figure.savefig(output / "average_precision_comparison.png", dpi=150)
    plt.close(ax.figure)


def save_roc_points(curves: dict[str, dict], output: Path) -> None:
    """Preserve aggregate ROC coordinates for reproducible comparison figures."""
    rows = [
        {"dataset": dataset, "model": model, "point": index,
         "false_positive_rate": float(fpr), "true_positive_rate": float(tpr)}
        for dataset, model_curves in curves.items()
        for model, values in model_curves.items()
        for index, (fpr, tpr) in enumerate(zip(values["fpr"], values["tpr"]))
    ]
    pd.DataFrame(rows).to_csv(output / "roc_curve_points.csv", index=False)


def save_head_roc_overview() -> Path:
    """Plot uniform-predictor head-injury ROC curves together and individually."""
    base = ROOT / "outputs/prti"
    directory = base / "head_injury_ml_uniform_evaluation"
    points_path = directory / "roc_curve_points.csv"
    metrics_path = directory / "head_injury_metrics.csv"
    metadata_path = directory / "run_metadata.json"
    if not all(path.exists() for path in (points_path, metrics_path, metadata_path)):
        raise FileNotFoundError("Run --target headInjuriesSuffered --head-uniform-evaluation first")
    points = pd.read_csv(points_path)
    metrics = pd.read_csv(metrics_path)
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("target") != "headInjuriesSuffered" or not metadata.get("head_uniform_evaluation"):
        raise ValueError("ROC overview requires the uniform head-injury evaluation")
    if any(tuple(columns) != HEAD_UNIFORM_PREDICTORS for columns in metadata["predictors_by_dataset"].values()):
        raise ValueError("The two datasets did not use the same head-injury predictors")
    model_names = tuple(head_uniform_models(metadata["seed"]))
    expected = {(dataset, model) for dataset in ("original", "anonymized") for model in model_names}
    observed = set(zip(points.dataset, points.model))
    if observed != expected:
        raise ValueError(f"Incomplete uniform ROC points: {expected ^ observed}")

    output = base / "head_injury_roc_overview"
    output.mkdir(parents=True, exist_ok=True)

    def plot_model(ax: plt.Axes, model: str) -> None:
        for dataset, color in (("original", "#1565c0"), ("anonymized", "#d65f0e")):
            curve = points[(points.dataset == dataset) & (points.model == model)].sort_values("point")
            score = metrics.loc[(metrics.dataset == dataset) & (metrics.model == model), "roc_auc"]
            if len(score) != 1 or curve.empty:
                raise ValueError(f"Missing ROC score or points for {dataset} / {model}")
            ax.plot(curve.false_positive_rate, curve.true_positive_rate, color=color,
                    linewidth=1.7, label=f"{dataset.capitalize()} (AUROC {score.iloc[0]:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=0.8)
        ax.set(title=display_model_name(model), xlabel="False positive rate",
               ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=0.18)
        ax.legend(fontsize=8, loc="lower right")

    fig, axes = plt.subplots(3, 3, figsize=(16, 14), squeeze=False)
    fig.suptitle("Head injury: same 27 QIDs + five vital signs for every model", fontsize=17, y=0.995)
    plot_axes = [*axes[0], *axes[1], axes[2, 1]]
    for ax, model in zip(plot_axes, model_names):
        plot_model(ax, model)
    for ax in (axes[2, 0], axes[2, 2]):
        ax.axis("off")
    fig.text(0.5, 0.006, "Same 70/30 row split; each dataset is fitted separately. Curves are descriptive for this fixed release.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.023, 1, 0.98), h_pad=1.6)
    fig.savefig(output / "roc_all_models.png", dpi=150)
    fig.savefig(output / "roc_all_models.pdf")
    plt.close(fig)
    for model in model_names:
        individual, ax = plt.subplots(figsize=(6, 5))
        plot_model(ax, model)
        individual.tight_layout()
        slug = model.lower().replace(" ", "_")
        individual.savefig(output / f"roc_{slug}.png", dpi=200)
        plt.close(individual)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--target", choices=tuple(TARGET_LABELS), default=TARGET,
                        help="Outcome to predict; mortality is the existing default")
    parser.add_argument("--output-dir", type=Path,
                        help="Defaults to a target-specific output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold-mode", choices=("default", "cv-f1"), default="default",
                        help="Optional F1 threshold selected from training-fold predictions")
    parser.add_argument("--exclude-seatbelt", action="store_true", help="28-QID sensitivity analysis")
    parser.add_argument("--quick", action="store_true", help="Logistic Regression smoke run")
    parser.add_argument("--training-study", action="store_true",
                        help="Repeated nested CV on training rows only; no held-out test evaluation")
    parser.add_argument("--qid-subset-study", action="store_true",
                        help="Prespecified 3/5/8/12/29-QID research subsets on training rows only")
    parser.add_argument("--improvement-study", action="store_true",
                        help="Focused RF/Extra Trees/HistGB comparison on training rows only")
    parser.add_argument("--clinical-study", action="store_true",
                        help="Separate six-clinical-field experiment on training rows only")
    parser.add_argument("--clinical-evaluation", action="store_true",
                        help="Exploratory 70/30 check of combined QIDs and clinical fields on the previously viewed test split")
    parser.add_argument("--clinical-only-evaluation", action="store_true",
                        help="Exploratory head-injury 70/30 check using presentation vital signs only")
    parser.add_argument("--head-uniform-evaluation", action="store_true",
                        help="Fit all seven head-injury models on the same 27 QIDs and five vital signs")
    parser.add_argument("--head-roc-overview", action="store_true",
                        help="Plot uniform head-injury ROC points together and in individual PNGs")
    args = parser.parse_args()
    if args.head_roc_overview:
        output = save_head_roc_overview()
        print(f"Saved head-injury ROC overview to {output}")
        return
    if args.target != TARGET and (
        args.training_study or args.qid_subset_study or args.improvement_study or
        (args.target != "headInjuriesSuffered" and (args.clinical_study or args.clinical_evaluation))
    ):
        parser.error("These study modes support mortality or the head-injury clinical experiment only")
    if args.clinical_only_evaluation and args.target != "headInjuriesSuffered":
        parser.error("--clinical-only-evaluation is specific to headInjuriesSuffered")
    if args.head_uniform_evaluation and args.target != "headInjuriesSuffered":
        parser.error("--head-uniform-evaluation is specific to headInjuriesSuffered")
    study_count = sum((args.training_study, args.qid_subset_study, args.improvement_study, args.clinical_study))
    if study_count and (
        args.quick or args.exclude_seatbelt or args.threshold_mode != "default" or
        study_count > 1
    ):
        parser.error("Study modes define their own predictors and models; do not combine them with each other or --quick, --exclude-seatbelt, or --threshold-mode")
    clinical_evaluation = args.clinical_evaluation or args.clinical_only_evaluation or args.head_uniform_evaluation
    if clinical_evaluation and (study_count or args.exclude_seatbelt or args.quick or sum((args.clinical_evaluation, args.clinical_only_evaluation, args.head_uniform_evaluation)) > 1):
        parser.error("Clinical evaluation defines its own predictors and models; do not combine it with other modes, --exclude-seatbelt, or --quick")
    columns = tuple(column for column in PRTI_QIDS if not (args.exclude_seatbelt and column == "carSeatBeltUse"))
    frames, member = load_frames(args.archive)
    positive, negative = TARGET_LABELS[args.target]
    for name, frame in frames.items():
        if frame[args.target].isna().any() or set(frame[args.target]) != {positive, negative}:
            raise ValueError(f"Unexpected {args.target} labels in {name}")
    y = (frames["original"][args.target] == positive).astype(int).to_numpy()
    train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=args.seed)
    assert not set(train_idx) & set(test_idx)
    default_output = ROOT / "outputs/prti" / f"{TARGET_SLUGS[args.target]}_ml"
    if args.clinical_study:
        default_output = default_output.with_name(default_output.name + "_clinical_study")
    elif args.clinical_only_evaluation:
        default_output = default_output.with_name(default_output.name + "_clinical_only_evaluation")
    elif args.head_uniform_evaluation:
        default_output = default_output.with_name(default_output.name + "_uniform_evaluation")
    elif args.clinical_evaluation:
        default_output = default_output.with_name(default_output.name + "_clinical_evaluation")
    output = (args.output_dir or default_output).resolve()
    if args.target != TARGET and output == DEFAULT_OUTPUT.resolve():
        parser.error("The mortality output directory cannot be used for another target")
    existing_metadata = output / "run_metadata.json"
    if existing_metadata.exists():
        existing_target = json.loads(existing_metadata.read_text()).get("target")
        if existing_target != args.target:
            parser.error(f"Output directory already contains results for target {existing_target!r}")
    output.mkdir(parents=True, exist_ok=True)
    if args.qid_subset_study:
        run_qid_subset_study(frames, train_idx, output, args.seed, args.archive, member)
        return
    if study_count:
        run_training_study(frames, train_idx, output, args.seed, args.archive, member,
                           improvement=args.improvement_study, clinical=args.clinical_study,
                           target=args.target)
        return
    if clinical_evaluation:
        clinical_fields = HEAD_PRESENTATION_FIELDS if args.target == "headInjuriesSuffered" else CLINICAL_FIELDS
        if args.head_uniform_evaluation:
            if len(HEAD_UNIFORM_QIDS) != 27 or len(HEAD_UNIFORM_PREDICTORS) != 32:
                raise ValueError("Uniform head-injury predictor configuration changed")
            dataset_columns = {name: HEAD_UNIFORM_PREDICTORS for name in frames}
            clinical_choices = head_uniform_models(args.seed)
        else:
            dataset_columns = {
                name: (
                    *((column for column in PRTI_QIDS if column not in high_missing_qids(frame.iloc[train_idx])) if not args.clinical_only_evaluation else ()),
                    *clinical_fields,
                )
                for name, frame in frames.items()
            }
            clinical_choices = {
                "Logistic Regression": models(args.seed)["Logistic Regression"],
                "Random Forest": models(args.seed)["Random Forest"],
                "Hist Gradient Boosting": improvement_models(args.seed)["Hist Gradient Boosting"],
            }
    else:
        dataset_columns = {name: columns for name in frames}
        clinical_choices = None
    rows, curves = [], {}
    for name, frame in frames.items():
        dataset_rows, curves[name] = evaluate_one(
            frame, name, dataset_columns[name], train_idx, test_idx, args.seed,
            args.quick, args.threshold_mode, choices_override=clinical_choices,
            zero_vitals_missing=clinical_evaluation,
            target=args.target, positive=positive,
        )
        rows.extend(dataset_rows)
    results = pd.DataFrame(rows)
    if args.target == "headInjuriesSuffered" and clinical_evaluation:
        results.insert(2, "predictor_set", "Presentation vitals only" if args.clinical_only_evaluation else "27 QIDs + five presentation vital signs" if args.head_uniform_evaluation else "Reduced QIDs + presentation vitals")
    metrics_name = "metrics.csv" if args.target == TARGET else f"{TARGET_SLUGS[args.target]}_metrics.csv"
    results.to_csv(output / metrics_name, index=False)
    save_figures(curves, results, output, target=args.target, positive=positive)
    save_roc_points(curves, output)
    metadata = {
        "target": args.target, "positive_class": positive,
        "predictors": list(columns) if not clinical_evaluation else None,
        "predictors_by_dataset": {
            name: list(selected_columns) for name, selected_columns in dataset_columns.items()
        },
        "train_fraction": 0.7, "test_fraction": 0.3, "seed": args.seed,
        "split": "shared stratified row indices; dataset-specific preprocessing, CV, fitting, and testing",
        "cv": "3-fold stratified on training data; model selection by average precision",
        "prediction_threshold": args.threshold_mode,
        "threshold_policy": "cv-f1 uses out-of-fold training predictions after training-only hyperparameter search; test labels never set the threshold",
        "model_selection": "one candidate per dataset selected by training CV average precision; all test rows are descriptive comparisons",
        "selected_model_by_training_cv": {
            name: str(results.loc[(results.dataset == name) & results.selected_by_training_cv, "model"].iloc[0])
            for name in frames
        },
        "leakage_audit": {
            "fitted_ml_preprocessing_and_models_use_training_rows_only": True,
            "unchanged_sensitive_attributes_checked_for_row_alignment": True,
            "original_full_row_duplicates": int(frames["original"].duplicated(keep=False).sum()),
            "patient_identifier_available_for_group_split": False,
            "anonymized_release_generated_before_ml_split_using_full_cohort_and_sensitive_attributes": True,
            "anonymized_test_is_strictly_independent": False,
        },
        "source_original": str(DEFAULT_PRTI_SOURCE), "sha256_original": hash_file(DEFAULT_PRTI_SOURCE),
        "source_anonymized_archive": str(args.archive.resolve()), "sha256_archive": hash_file(args.archive),
        "archive_member": member, "scikit_learn_version": sklearn.__version__,
        "quick": args.quick,
        "clinical_evaluation": clinical_evaluation,
        "clinical_only_evaluation": args.clinical_only_evaluation,
        "head_uniform_evaluation": args.head_uniform_evaluation,
        "clinical_fields": list(clinical_fields) if clinical_evaluation else [],
        "zero_vital_values_to_missing": clinical_evaluation,
        "test_reuse_warning": "This target's 30% split was already inspected in earlier QID-only work; clinical results are exploratory, not a new independent confirmation." if clinical_evaluation else None,
        "target_selection_note": "This target was evaluated after earlier outcome experiments on the same cohort; treat this one-split result as exploratory." if args.target != TARGET else None,
        ("train_deaths" if args.target == TARGET else "train_positives"): int(y[train_idx].sum()),
        ("test_deaths" if args.target == TARGET else "test_positives"): int(y[test_idx].sum()),
        "unique_predictor_patterns": {
            name: int(frame.loc[:, dataset_columns[name]].drop_duplicates().shape[0])
            for name, frame in frames.items()
        },
        "note": "Exploratory utility evidence from one stratified split."
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()

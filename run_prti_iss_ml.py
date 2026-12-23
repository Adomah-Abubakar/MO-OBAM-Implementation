"""Exploratory four-class ISS utility comparison on original and anonymized data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from run_prti_ml import (
    DEFAULT_ARCHIVE,
    DEFAULT_PRTI_SOURCE,
    HEAD_UNIFORM_PREDICTORS,
    ROOT,
    display_model_name,
    hash_file,
    head_uniform_models,
    load_frames,
    predictors,
    preprocessing,
)
from mo_obam.prti_data import PRTIDataAdapter


TARGET = "catIss"
CLASSES = ("Mild (<=8)", "moderate(9-15)", "severe(16-24)", "Critical(>=25)")
DEFAULT_OUTPUT = ROOT / "outputs/prti/iss_multiclass_ml"
CLINICAL_FIELDS = (
    "totalGcs", "heartRateBpm", "systolicRange", "diastolicRange",
    "temperatureDegreeCelsius", "oxygenSaturation",
)
CRASH_CONTEXT = (
    "childsAge", "sexOfTheChild", "typeOfRoadUser", "crashType",
    "mechanismOfInjury", "perceivedSpeeding", "typeOfRoad", "circumstancesOfInjury",
)
INJURY_FINDINGS = (
    "sufferedMultipleInjuries", "headInjuriesSuffered", "facialInjuriesSuffered",
    "neckInjuriesSuffered", "abdomenInjuriesSuffered", "upperLimbsInjuriesSuffered",
    "lowerLimbsInjuriesSuffered", "superficialExternalInjuriesSuff", "musculoskeletalPain",
)
DETAILED_INJURY_FINDINGS = (
    "skullFracture", "intracranialHemorrhage", "epiduralHemorrhage",
    "subarachnoidHemorrhage", "concussion", "cerebralContusion",
)
SA_ONLY_SET = (*INJURY_FINDINGS, *DETAILED_INJURY_FINDINGS, *CLINICAL_FIELDS)
FIXED_QID_SETS = {
    "demographics_3": ("childsAge", "sexOfTheChild", "typeOfRoadUser", *SA_ONLY_SET),
    "crash_8": (*CRASH_CONTEXT, *SA_ONLY_SET),
}
PREDICTOR_SETS = {
    "Clinical only": CLINICAL_FIELDS,
    "Crash context + clinical": (*CRASH_CONTEXT, *CLINICAL_FIELDS),
    "QIDs + clinical": (*HEAD_UNIFORM_PREDICTORS, "totalGcs"),
    "Broad injuries + clinical": (*INJURY_FINDINGS, *CLINICAL_FIELDS),
    "Crash + broad injuries + clinical": (*CRASH_CONTEXT, *INJURY_FINDINGS, *CLINICAL_FIELDS),
    "QIDs + broad injuries + clinical": (*HEAD_UNIFORM_PREDICTORS, "totalGcs", *INJURY_FINDINGS),
    "QIDs + detailed injuries + clinical": (*HEAD_UNIFORM_PREDICTORS, "totalGcs", *INJURY_FINDINGS, *DETAILED_INJURY_FINDINGS),
}


def inconsistent_iss_rows(frame: pd.DataFrame) -> np.ndarray:
    """Find source labels inconsistent with the stated numeric ISS ranges."""
    score = pd.to_numeric(frame["iss"], errors="coerce")
    expected = pd.Series(pd.NA, index=frame.index, dtype="string")
    expected.loc[score.le(8)] = CLASSES[0]
    expected.loc[score.between(9, 15)] = CLASSES[1]
    expected.loc[score.between(16, 24)] = CLASSES[2]
    expected.loc[score.ge(25)] = CLASSES[3]
    return frame[TARGET].astype("string").ne(expected).fillna(True).to_numpy()


def load_standalone(
    dataset: str, archive: Path, anonymized_csv: Path | None = None,
) -> tuple[dict[str, pd.DataFrame], str | None]:
    """Load only the requested dataset; no other dataset enters this process."""
    if dataset == "original":
        return {dataset: PRTIDataAdapter().load_source()}, None
    if anonymized_csv is not None:
        return {dataset: pd.read_csv(anonymized_csv)}, None
    with ZipFile(archive) as source:
        matches = [name for name in source.namelist() if name.endswith("/prti_anonymized_final.csv")]
        if len(matches) != 1:
            raise ValueError(f"Expected one final anonymized CSV in {archive}; found {len(matches)}")
        with source.open(matches[0]) as member:
            return {dataset: pd.read_csv(member)}, matches[0]


def training_predictor_study(
    frames: dict[str, pd.DataFrame], train_idx: np.ndarray, seed: int, output: Path
) -> tuple[str, pd.DataFrame]:
    """Compare fixed feature sets using training rows only; select on anonymized CV."""
    choices = head_uniform_models(seed)
    screened_models = ("Logistic Regression", "Random Forest", "Hist Gradient Boosting")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    rows = []
    for dataset, frame in frames.items():
        y_train = frame[TARGET].to_numpy()[train_idx]
        for set_name, columns in PREDICTOR_SETS.items():
            x_train = predictors(frame, columns, zero_vitals_missing=True).iloc[train_idx]
            for model_name in screened_models:
                estimator, grid = choices[model_name]
                pipeline = Pipeline([("prep", preprocessing(columns)), ("model", estimator)])
                search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=cv, refit=False, n_jobs=1)
                search.fit(x_train, y_train)
                rows.append({
                    "dataset": dataset, "predictor_set": set_name,
                    "prediction_stage": "injury assessment" if "injuries" in set_name.lower() else "presentation",
                    "predictor_count": len(columns), "model": display_model_name(model_name),
                    "best_mean_training_cv_macro_f1": search.best_score_,
                    "best_parameters": json.dumps(search.best_params_, sort_keys=True),
                })
                print(f"CV {dataset:10s} {set_name:37s} {display_model_name(model_name):28s} {search.best_score_:.3f}", flush=True)
    study = pd.DataFrame(rows)
    study.to_csv(output / "predictor_study_training_cv.csv", index=False)
    selection_dataset = "anonymized" if "anonymized" in frames else next(iter(frames))
    winner = study.loc[study.dataset.eq(selection_dataset)].sort_values(
        ["best_mean_training_cv_macro_f1", "predictor_count", "predictor_set"],
        ascending=[False, True, True],
    ).iloc[0]
    return str(winner.predictor_set), study


def stability_study(
    frame: pd.DataFrame, dataset: str, train_idx: np.ndarray,
    columns: tuple[str, ...], seed: int, output: Path, archive: Path,
    all_models: bool = False,
) -> None:
    """Nested repeated CV on training rows; diagnose anomalous model directions."""
    x = predictors(frame, columns, zero_vitals_missing=True).iloc[train_idx]
    y = frame[TARGET].to_numpy()[train_idx]
    outer_cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=3, random_state=seed + 100)
    names = tuple(head_uniform_models(seed)) if all_models else (
        "Decision Tree", "Gaussian Naive Bayes", "Random Forest"
    )
    rows = []
    for fold, (fit_idx, validation_idx) in enumerate(outer_cv.split(x, y), start=1):
        inner_cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed + fold + 1000)
        for name in names:
            estimator, grid = head_uniform_models(seed + fold)[name]
            pipeline = Pipeline([("prep", preprocessing(columns)), ("model", estimator)])
            search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=inner_cv, refit=True, n_jobs=1)
            search.fit(x.iloc[fit_idx], y[fit_idx])
            prediction = search.predict(x.iloc[validation_idx])
            rows.append({
                "dataset": dataset, "outer_fold": fold, "model": display_model_name(name),
                "fit_n": len(fit_idx), "validation_n": len(validation_idx),
                "validation_macro_f1": f1_score(y[validation_idx], prediction, labels=CLASSES, average="macro", zero_division=0),
                "validation_accuracy": accuracy_score(y[validation_idx], prediction),
                "best_parameters": json.dumps(search.best_params_, sort_keys=True),
            })
        print(f"{dataset} stability fold {fold}/9 complete", flush=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(output / "stability_cv_folds.csv", index=False)
    summary = folds.groupby(["dataset", "model"], as_index=False).agg(
        mean_macro_f1=("validation_macro_f1", "mean"),
        sd_macro_f1=("validation_macro_f1", "std"),
        mean_accuracy=("validation_accuracy", "mean"),
    )
    summary.to_csv(output / "stability_cv_summary.csv", index=False)
    (output / "run_metadata.json").write_text(json.dumps({
        "dataset_scope": dataset, "target": TARGET, "predictors": columns, "seed": seed,
        "outer_cv": "3 repeats of 3 stratified folds on the 70% training portion only",
        "inner_cv": "2 stratified folds for hyperparameter choice inside each outer fit fold",
        "models": names,
        "test_rows_used": False,
        "source_original": str(DEFAULT_PRTI_SOURCE) if dataset == "original" else None,
        "source_anonymized_archive": str(archive.resolve()) if dataset == "anonymized" else None,
    }, indent=2) + "\n")


def evaluate_dataset(
    frame: pd.DataFrame,
    dataset: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
    quick: bool,
    columns: tuple[str, ...],
) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
    x = predictors(frame, columns, zero_vitals_missing=True)
    y = frame[TARGET].to_numpy()
    x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    choices = head_uniform_models(seed)
    if quick:
        choices = {"Logistic Regression": choices["Logistic Regression"]}
    choices["Majority-class baseline"] = (DummyClassifier(strategy="most_frequent"), {})
    metrics_rows, class_rows, matrices = [], [], {}
    for model_name, (estimator, grid) in choices.items():
        pipeline = Pipeline([("prep", preprocessing(columns)), ("model", estimator)])
        if grid:
            search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=cv, refit=True, n_jobs=1)
            search.fit(x_train, y_train)
            fitted, cv_score, parameters = search.best_estimator_, search.best_score_, search.best_params_
        else:
            fitted = pipeline.fit(x_train, y_train)
            cv_score, parameters = np.nan, {}
        predicted = fitted.predict(x_test)
        probabilities = fitted.predict_proba(x_test)
        probability_by_class = np.zeros((len(y_test), len(CLASSES)))
        for column, label in enumerate(fitted.classes_):
            probability_by_class[:, CLASSES.index(label)] = probabilities[:, column]
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, predicted, labels=CLASSES, zero_division=0
        )
        matrix = confusion_matrix(y_test, predicted, labels=CLASSES)
        matrices[model_name] = matrix
        aucs = []
        for class_index, label in enumerate(CLASSES):
            actual_binary = (y_test == label).astype(int)
            score = probability_by_class[:, class_index]
            auc = roc_auc_score(actual_binary, score)
            aucs.append(auc)
            fpr, tpr, _ = roc_curve(actual_binary, score)
            class_rows.append({
                "dataset": dataset, "model": display_model_name(model_name), "class": label,
                "test_support": int(support[class_index]), "precision": precision[class_index],
                "recall": recall[class_index], "f1": f1[class_index], "one_vs_rest_auroc": auc,
                "roc_fpr": json.dumps(fpr.tolist()), "roc_tpr": json.dumps(tpr.tolist()),
            })
        metrics_rows.append({
            "dataset": dataset, "model": display_model_name(model_name),
            "train_n": len(train_idx), "test_n": len(test_idx),
            "cv_macro_f1": cv_score, "best_parameters": json.dumps(parameters, sort_keys=True),
            "accuracy": accuracy_score(y_test, predicted),
            "balanced_accuracy": balanced_accuracy_score(y_test, predicted),
            "macro_precision": float(np.mean(precision)),
            "macro_recall": float(np.mean(recall)),
            "macro_f1": f1_score(y_test, predicted, labels=CLASSES, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_test, predicted, labels=CLASSES, average="weighted", zero_division=0),
            "macro_one_vs_rest_auroc": float(np.mean(aucs)),
        })
        print(f"{dataset:10s} {display_model_name(model_name):28s} macro F1={metrics_rows[-1]['macro_f1']:.3f}", flush=True)
    return metrics_rows, class_rows, matrices


def save_figures(class_rows: pd.DataFrame, matrices: dict, output: Path) -> None:
    for dataset, model_matrices in matrices.items():
        for model, matrix in model_matrices.items():
            safe_name = model.lower().replace(" ", "_")
            fig, ax = plt.subplots(figsize=(7, 6))
            image = ax.imshow(matrix, cmap="Blues")
            ax.figure.colorbar(image, ax=ax)
            ax.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES, yticklabels=CLASSES,
                   xlabel="Predicted", ylabel="Actual", title=f"{dataset}: {display_model_name(model)}")
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            for row in range(4):
                for col in range(4):
                    ax.text(col, row, int(matrix[row, col]), ha="center", va="center")
            fig.tight_layout()
            fig.savefig(output / f"confusion_{dataset}_{safe_name}.png", dpi=150)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(7, 6))
            for _, record in class_rows.loc[(class_rows.dataset == dataset) & (class_rows.model == display_model_name(model))].iterrows():
                ax.plot(json.loads(record.roc_fpr), json.loads(record.roc_tpr),
                        label=f"{record['class']} (AUC {record.one_vs_rest_auroc:.3f})")
            ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=0.8)
            ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1),
                   title=f"{dataset}: {display_model_name(model)}")
            ax.legend(fontsize=8, loc="lower right")
            fig.tight_layout()
            fig.savefig(output / f"roc_{dataset}_{safe_name}.png", dpi=150)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--anonymized-csv", type=Path, help="Use this patient-level anonymized CSV in a standalone run")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", choices=("both", "original", "anonymized"), default="both",
                        help="Run a dataset entirely on its own, or retain the earlier paired comparison")
    parser.add_argument("--quick", action="store_true", help="Logistic Regression and baseline smoke run")
    parser.add_argument("--include-gcs", action="store_true", help="Add total GCS as a presentation-time candidate predictor")
    parser.add_argument("--predictor-study", action="store_true", help="Training-only feature search, then exploratory seven-model evaluation of selected set")
    parser.add_argument("--sa-only-evaluation", action="store_true", help="Seven-model QID ablation using only clinical and injury sensitive attributes")
    parser.add_argument("--qid-injury-evaluation", action="store_true", help="Use the fixed QID, clinical, and detailed-injury predictor set")
    parser.add_argument("--fixed-feature-set", choices=tuple(FIXED_QID_SETS),
                        help="Evaluate a prespecified smaller QID set plus the same clinical and injury fields")
    parser.add_argument("--stability-study", action="store_true", help="Nested repeated training CV for Decision Tree, Gaussian NB, and Random Forest")
    parser.add_argument("--all-models", action="store_true", help="Include all seven models in the training-only stability study")
    args = parser.parse_args()
    if sum((args.predictor_study, args.sa_only_evaluation, args.qid_injury_evaluation, args.include_gcs, bool(args.fixed_feature_set))) > 1:
        parser.error("Choose at most one feature-set mode")
    if args.predictor_study and args.quick:
        parser.error("--predictor-study cannot be combined with --quick")
    if args.stability_study and (not args.qid_injury_evaluation or args.dataset == "both" or args.quick):
        parser.error("--stability-study requires --qid-injury-evaluation and one standalone dataset")
    if args.all_models and not args.stability_study:
        parser.error("--all-models requires --stability-study")
    if args.anonymized_csv is not None and args.dataset != "anonymized":
        parser.error("--anonymized-csv requires --dataset anonymized")
    output = args.output_dir.resolve()
    if args.predictor_study and args.output_dir == DEFAULT_OUTPUT:
        output = DEFAULT_OUTPUT.with_name(DEFAULT_OUTPUT.name + "_predictor_study").resolve()
    elif args.sa_only_evaluation and args.output_dir == DEFAULT_OUTPUT:
        output = DEFAULT_OUTPUT.with_name(DEFAULT_OUTPUT.name + "_sa_only").resolve()
    elif args.qid_injury_evaluation and args.output_dir == DEFAULT_OUTPUT:
        output = DEFAULT_OUTPUT.with_name(DEFAULT_OUTPUT.name + "_qid_injury").resolve()
    elif args.fixed_feature_set and args.output_dir == DEFAULT_OUTPUT:
        output = DEFAULT_OUTPUT.with_name(DEFAULT_OUTPUT.name + f"_{args.fixed_feature_set}").resolve()
    elif args.include_gcs and args.output_dir == DEFAULT_OUTPUT:
        output = DEFAULT_OUTPUT.with_name(DEFAULT_OUTPUT.name + "_gcs").resolve()
    if args.dataset != "both" and args.output_dir == DEFAULT_OUTPUT:
        output = output.with_name(output.name + f"_{args.dataset}_seed{args.seed}")
        if args.stability_study:
            output = output.with_name(output.name + ("_stability_all" if args.all_models else "_stability"))
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output directory already contains files: {output}")
    frames, member = load_frames(args.archive) if args.dataset == "both" else load_standalone(args.dataset, args.archive, args.anonymized_csv)
    reference = next(iter(frames.values()))
    for dataset, frame in frames.items():
        if frame[TARGET].isna().any() or set(frame[TARGET]) != set(CLASSES):
            raise ValueError(f"Unexpected or missing ISS category labels in {dataset}")
        if args.dataset == "both" and not frame[TARGET].equals(reference[TARGET]):
            raise ValueError(f"{dataset} ISS labels are not row-aligned with the original")
    bad = inconsistent_iss_rows(reference)
    bad_indices = np.flatnonzero(bad).tolist()
    frames = {name: frame.loc[~bad].reset_index(drop=True) for name, frame in frames.items()}
    y = next(iter(frames.values()))[TARGET].to_numpy()
    train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=args.seed)
    if set(train_idx).intersection(test_idx):
        raise AssertionError("Training and test indices overlap")
    output.mkdir(parents=True)
    selected_set = None
    if args.predictor_study:
        selected_set, _ = training_predictor_study(frames, train_idx, args.seed, output)
        columns = PREDICTOR_SETS[selected_set]
    elif args.sa_only_evaluation:
        selected_set = "Detailed injuries + clinical (SA only)"
        columns = SA_ONLY_SET
    elif args.qid_injury_evaluation:
        selected_set = "QIDs + detailed injuries + clinical"
        columns = PREDICTOR_SETS[selected_set]
    elif args.fixed_feature_set:
        selected_set = f"{args.fixed_feature_set} QIDs + detailed injuries + clinical"
        columns = FIXED_QID_SETS[args.fixed_feature_set]
    else:
        columns = (*HEAD_UNIFORM_PREDICTORS, "totalGcs") if args.include_gcs else HEAD_UNIFORM_PREDICTORS
    if args.stability_study:
        dataset = next(iter(frames))
        stability_study(frames[dataset], dataset, train_idx, columns, args.seed, output, args.archive, args.all_models)
        print(f"Saved training-only stability results to {output}")
        return
    metrics, per_class, matrices = [], [], {}
    for dataset, frame in frames.items():
        dataset_metrics, dataset_classes, matrices[dataset] = evaluate_dataset(
            frame, dataset, train_idx, test_idx, args.seed, args.quick, columns
        )
        metrics.extend(dataset_metrics)
        per_class.extend(dataset_classes)
    metrics_frame = pd.DataFrame(metrics)
    classes_frame = pd.DataFrame(per_class)
    metrics_frame.to_csv(output / "iss_multiclass_metrics.csv", index=False)
    classes_frame.drop(columns=["roc_fpr", "roc_tpr"]).to_csv(output / "iss_multiclass_per_class.csv", index=False)
    roc_rows = [
        {"dataset": record.dataset, "model": record.model, "class": record["class"],
         "point": index, "false_positive_rate": fpr, "true_positive_rate": tpr}
        for _, record in classes_frame.iterrows()
        for index, (fpr, tpr) in enumerate(zip(json.loads(record.roc_fpr), json.loads(record.roc_tpr)))
    ]
    pd.DataFrame(roc_rows).to_csv(output / "iss_multiclass_roc_points.csv", index=False)
    save_figures(classes_frame, matrices, output)
    metadata = {
        "target": TARGET, "classes": CLASSES, "predictors": columns,
        "include_gcs": args.include_gcs,
        "predictor_study": args.predictor_study,
        "sa_only_evaluation": args.sa_only_evaluation,
        "qid_injury_evaluation": args.qid_injury_evaluation,
        "fixed_feature_set": args.fixed_feature_set,
        "candidate_predictor_sets": {name: list(fields) for name, fields in PREDICTOR_SETS.items()} if args.predictor_study else None,
        "selected_predictor_set": selected_set,
        "selection_rule": "Highest anonymized training CV macro F1 among three screened models; ties prefer fewer predictors" if args.predictor_study else "QID ablation of the selected detailed-injury feature set" if args.sa_only_evaluation else "Fixed feature set from the completed predictor study" if args.qid_injury_evaluation else "Prespecified domain QID subset; both fixed subsets are reported" if args.fixed_feature_set else None,
        "prediction_stage": "injury assessment" if selected_set and "injuries" in selected_set.lower() else "presentation",
        "timing_caveat": "Confirm source-record timing of clinical and injury-finding fields before interpreting as a prediction at the stated stage" if args.include_gcs or args.predictor_study or args.sa_only_evaluation or args.qid_injury_evaluation or args.fixed_feature_set else None,
        "excluded_inconsistent_source_row_indices_zero_based": bad_indices,
        "target_label_policy": "Exclude source labels that disagree with stated numeric ISS ranges; do not relabel them",
        "class_counts_after_exclusion": next(iter(frames.values()))[TARGET].value_counts().reindex(CLASSES).to_dict(),
        "train_class_counts": pd.Series(y[train_idx]).value_counts().reindex(CLASSES).to_dict(),
        "test_class_counts": pd.Series(y[test_idx]).value_counts().reindex(CLASSES).to_dict(),
        "seed": args.seed, "train_fraction": 0.7, "test_fraction": 0.3,
        "dataset_scope": args.dataset,
        "split": "Standalone stratified split; this process loads and fits only the requested dataset" if args.dataset != "both" else "Shared stratified row indices for paired comparison; separately fitted pipelines per dataset",
        "cv": "3-fold stratified training-only search scored by macro F1",
        "excluded_leakage_fields": ["iss", "binaryIss", "abbreviatedInjuryScaleAis", "aisHeadNeckOrSpine", "aisFace", "aisChest", "aisAbdomenAndPelvic", "aisExtremities", "aisExternalOrSuperficial"],
        "anonymized_release_precedes_ml_split": True,
        "test_reuse_warning": "Earlier ISS test results were inspected before this feature variant was run; its test results are exploratory comparisons, not independent confirmation" if args.include_gcs or args.predictor_study or args.sa_only_evaluation or args.qid_injury_evaluation or args.fixed_feature_set else None,
        "sensitive_attribute_note": "Selected injury findings and clinical fields are sensitive attributes retained row by row; QID contribution must be evaluated against the SA-only result" if args.predictor_study or args.sa_only_evaluation or args.qid_injury_evaluation or args.fixed_feature_set else None,
        "interpretation": "Exploratory fixed-release research utility; not an independent estimate for future patients",
        "source_anonymized_archive": str(args.archive.resolve()) if "anonymized" in frames and args.anonymized_csv is None else None,
        "sha256_archive": hash_file(args.archive) if "anonymized" in frames and args.anonymized_csv is None else None,
        "source_anonymized_csv": str(args.anonymized_csv.resolve()) if args.anonymized_csv is not None else None,
        "sha256_anonymized_csv": hash_file(args.anonymized_csv) if args.anonymized_csv is not None else None,
        "source_original": str(DEFAULT_PRTI_SOURCE) if "original" in frames else None,
        "sha256_original": hash_file(DEFAULT_PRTI_SOURCE) if "original" in frames else None,
        "archive_member": member, "scikit_learn_version": sklearn.__version__, "quick": args.quick,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()

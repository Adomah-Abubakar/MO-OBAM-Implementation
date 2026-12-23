#!/usr/bin/env bash
# Run a fixed-release ML utility check and display aggregate results.
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"
project_python="$project_dir/.venv/bin/python"

if [[ ! -x "$project_python" ]]; then
  printf 'Missing project Python: %s\nCreate the virtual environment and install requirements.txt first.\n' "$project_python" >&2
  exit 1
fi
if ! "$project_python" -c 'import pandas, sklearn, matplotlib, xlrd' >/dev/null 2>&1; then
  printf 'ML dependencies are missing. Run: .venv/bin/python -m pip install -r requirements.txt\n' >&2
  exit 1
fi

arguments=("$@")
for argument in "${arguments[@]}"; do
  if [[ "$argument" == "--help" || "$argument" == "-h" ]]; then
    "$project_python" run_prti_ml.py --help
    exit 0
  fi
done
output_dir=""
quick=false
exclude_seatbelt=false
threshold_mode="default"
target="mortality"
training_study=false
qid_subset_study=false
improvement_study=false
clinical_study=false
clinical_evaluation=false
clinical_only_evaluation=false
head_uniform_evaluation=false
head_roc_overview=false
for ((index=0; index<${#arguments[@]}; index++)); do
  case "${arguments[index]}" in
    --quick) quick=true ;;
    --training-study) training_study=true ;;
    --qid-subset-study) qid_subset_study=true ;;
    --improvement-study) improvement_study=true ;;
    --clinical-study) clinical_study=true ;;
    --clinical-evaluation) clinical_evaluation=true ;;
    --clinical-only-evaluation) clinical_only_evaluation=true ;;
    --head-uniform-evaluation) head_uniform_evaluation=true ;;
    --head-roc-overview) head_roc_overview=true ;;
    --target)
      if ((index + 1 >= ${#arguments[@]})); then
        printf '%s\n' '--target requires mortality, sufferedMultipleInjuries, or headInjuriesSuffered' >&2
        exit 2
      fi
      target="${arguments[index+1]}"
      ((index+=1))
      ;;
    --target=*) target="${arguments[index]#--target=}" ;;
    --exclude-seatbelt) exclude_seatbelt=true ;;
    --threshold-mode)
      if ((index + 1 >= ${#arguments[@]})); then
        printf '%s\n' '--threshold-mode requires default or cv-f1' >&2
        exit 2
      fi
      threshold_mode="${arguments[index+1]}"
      ((index+=1))
      ;;
    --threshold-mode=*) threshold_mode="${arguments[index]#--threshold-mode=}" ;;
    --output-dir)
      if ((index + 1 >= ${#arguments[@]})); then
        printf '%s\n' '--output-dir requires a directory' >&2
        exit 2
      fi
      output_dir="${arguments[index+1]}"
      ((index+=1))
      ;;
    --output-dir=*) output_dir="${arguments[index]#--output-dir=}" ;;
  esac
done

if [[ -z "$output_dir" ]]; then
  output_dir="outputs/prti/mortality_ml"
  if [[ "$target" == "sufferedMultipleInjuries" ]]; then
    output_dir="outputs/prti/multiple_injuries_ml"
  fi
  if [[ "$target" == "headInjuriesSuffered" ]]; then
    output_dir="outputs/prti/head_injury_ml"
  fi
  if [[ "$training_study" == true ]]; then
    output_dir="${output_dir}_training_study"
  fi
  if [[ "$qid_subset_study" == true ]]; then
    output_dir="${output_dir}_qid_subset_study"
  fi
  if [[ "$improvement_study" == true ]]; then
    output_dir="${output_dir}_improvement_study"
  fi
  if [[ "$clinical_study" == true ]]; then
    output_dir="${output_dir}_clinical_study"
  fi
  if [[ "$clinical_evaluation" == true ]]; then
    output_dir="${output_dir}_clinical_evaluation"
  fi
  if [[ "$clinical_only_evaluation" == true ]]; then
    output_dir="${output_dir}_clinical_only_evaluation"
  fi
  if [[ "$head_uniform_evaluation" == true ]]; then
    output_dir="${output_dir}_uniform_evaluation"
  fi
  if [[ "$exclude_seatbelt" == true ]]; then output_dir="${output_dir}_28qid"; fi
  if [[ "$threshold_mode" == "cv-f1" ]]; then output_dir="${output_dir}_cvf1"; fi
  if [[ "$quick" == true ]]; then output_dir="${output_dir}_smoke"; fi
  arguments+=(--output-dir "$output_dir")
fi
if [[ "$output_dir" != /* ]]; then output_dir="$project_dir/$output_dir"; fi

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mo-obam-mpl}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/mo-obam-cache}"

"$project_python" run_prti_ml.py "${arguments[@]}"

if [[ "$head_roc_overview" == true ]]; then
  printf '%s\n' 'Saved combined ROC PNG/PDF and seven individual model PNGs in outputs/prti/head_injury_roc_overview/'
  exit 0
fi

if [[ "$qid_subset_study" == true ]]; then
  printf '\nQID-subset training-only study files: %s\n' "$output_dir"
  printf '%s\n' '  qid_subset_cv_summary.csv' '  qid_subset_cv_folds.csv' '  qid_subset_patterns.csv' '  qid_subset_average_precision.png' '  qid_subset_metadata.json'
  printf '\nThe 30%% ML test split was not evaluated in this study.\n'
  exit 0
fi

if [[ "$training_study" == true || "$improvement_study" == true || "$clinical_study" == true ]]; then
  printf '\nTraining-only study files: %s\n' "$output_dir"
  printf '%s\n' '  training_cv_summary.csv' '  training_cv_folds.csv' '  training_cv_average_precision.png' '  training_cv_metadata.json'
  printf '\nThe 30%% ML test split was not evaluated in this study. The pre-existing anonymized release still has its upstream target-information limitation.\n'
  exit 0
fi

metrics_name="metrics.csv"
positive_label="Died"
if [[ "$target" == "sufferedMultipleInjuries" ]]; then
  metrics_name="multiple_injuries_metrics.csv"
  positive_label="Yes"
fi
if [[ "$target" == "headInjuriesSuffered" ]]; then
  metrics_name="head_injury_metrics.csv"
  positive_label="Yes"
fi
"$project_python" - "$output_dir/$metrics_name" "$positive_label" <<'PY'
import sys
import pandas as pd

results = pd.read_csv(sys.argv[1])
columns = ["dataset", "model", "selected_by_training_cv", "roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "tp", "fp", "fn"]
if results["decision_threshold"].notna().any():
    columns.insert(3, "decision_threshold")
print(f"\nML-split test results ({sys.argv[2]} is the positive class)")
print(results[columns].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
PY

printf '\nSaved files: %s\n' "$output_dir"
printf '%s\n' "  $metrics_name" '  run_metadata.json' '  roc_curve_points.csv' '  roc_curves.png' '  precision_recall_curves.png' '  confusion_matrices.png' '  average_precision_comparison.png'
printf '\nInterpretation note: the anonymized release was built using the full cohort and sensitive attributes, including the selected target, before this ML split. Its test scores describe this fixed release; they are not a strict prospective estimate. See PRTI_ML_REPORT.md.\n'

"""Tong hop va so sanh cac ket qua validation hien co.

Script nay chi doc report/metadata da tao san va kich thuoc file model.
Khong load Parquet, khong load joblib, khong train va khong predict lai.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

BASELINE_METRICS_PATH = REPORTS_DIR / "baseline_validation_metrics.csv"
BASELINE_CM_PATH = REPORTS_DIR / "baseline_confusion_matrix.csv"
SGD_RECOMMENDATIONS_PATH = REPORTS_DIR / "sgd_threshold_recommendations.csv"
HGB_METRICS_PATH = REPORTS_DIR / "hgb_validation_metrics.csv"
HGB_CM_PATH = REPORTS_DIR / "hgb_confusion_matrix.csv"

SGD_METADATA_PATH = MODELS_DIR / "sgd_logistic_baseline_metadata.json"
HGB_METADATA_PATH = MODELS_DIR / "hist_gradient_boosting_baseline_metadata.json"
SGD_MODEL_PATH = MODELS_DIR / "sgd_logistic_baseline.joblib"
HGB_MODEL_PATH = MODELS_DIR / "hist_gradient_boosting_baseline.joblib"

COMPARISON_PATH = REPORTS_DIR / "validation_model_comparison.csv"
EFFICIENCY_PATH = REPORTS_DIR / "validation_model_efficiency.csv"
MARKDOWN_PATH = REPORTS_DIR / "validation_model_comparison.md"
METRICS_FIGURE_PATH = FIGURES_DIR / "validation_model_metrics_comparison.png"
ERRORS_FIGURE_PATH = FIGURES_DIR / "validation_model_errors_comparison.png"

PROBABILITY_METRICS = [
    "accuracy",
    "precision_attack",
    "recall_attack",
    "f1_attack",
    "specificity",
    "false_positive_rate",
    "false_negative_rate",
    "roc_auc",
    "average_precision",
]

COMPARISON_COLUMNS = [
    "model",
    "model_family",
    "threshold",
    "threshold_selection",
    "accuracy",
    "precision_attack",
    "recall_attack",
    "f1_attack",
    "specificity",
    "false_positive_rate",
    "false_negative_rate",
    "roc_auc",
    "average_precision",
    "matthews_corrcoef",
    "TN",
    "FP",
    "FN",
    "TP",
    "validation_rows",
]

EFFICIENCY_COLUMNS = [
    "model",
    "training_data_rows",
    "sampling_seconds",
    "fit_or_training_seconds",
    "model_inference_seconds",
    "validation_total_seconds",
    "flows_per_second",
    "n_iter_or_epochs",
    "model_size_bytes",
    "model_size_mb",
]


def load_csv(path: Path, required_columns: list[str]) -> pd.DataFrame:
    """Doc CSV nguon va kiem tra cac cot bat buoc."""
    if not path.exists():
        raise FileNotFoundError(f"Thieu file report nguon: {path}")

    df = pd.read_csv(path)
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{path} thieu cot bat buoc: {missing_columns}")
    return df


def load_metadata(path: Path, expected_name: str) -> dict[str, Any]:
    """Doc metadata JSON de xac nhan dung artifact can so sanh."""
    if not path.exists():
        raise FileNotFoundError(f"Thieu metadata model: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    model_name = data.get("model_name")
    if model_name != expected_name:
        raise ValueError(
            f"{path} co model_name={model_name!r}, khong phai {expected_name!r}."
        )
    return data


def require_single_row(
    df: pd.DataFrame,
    source_path: Path,
    selector_column: str,
    selector_value: str,
) -> pd.Series:
    """Lay dung mot dong theo model/strategy; neu thieu hoac trung thi loi."""
    rows = df[df[selector_column] == selector_value]
    if len(rows) != 1:
        raise ValueError(
            f"{source_path} phai co dung 1 dong {selector_column}="
            f"{selector_value!r}, hien co {len(rows)}."
        )
    return rows.iloc[0]


def require_number(row: pd.Series, column: str, source_name: str) -> float:
    """Lay gia tri so va khong cho phep missing/NaN am tham."""
    if column not in row.index:
        raise ValueError(f"{source_name} thieu cot {column!r}.")
    value = pd.to_numeric(row[column], errors="coerce")
    if pd.isna(value):
        raise ValueError(f"{source_name} co gia tri thieu/khong hop le o cot {column!r}.")
    return float(value)


def require_int(row: pd.Series, column: str, source_name: str) -> int:
    """Lay gia tri nguyen tu report va bao loi neu khong hop le."""
    value = require_number(row, column, source_name)
    if not float(value).is_integer():
        raise ValueError(f"{source_name} cot {column!r} khong phai so nguyen: {value}.")
    return int(value)


def format_threshold_for_name(threshold: float) -> str:
    """Dinh dang threshold de dua vao ten model trong report."""
    if math.isclose(threshold, 0.5, abs_tol=1e-12):
        return "0.50"
    text = f"{threshold:.6f}".rstrip("0").rstrip(".")
    return text if text else "0"


def model_size(path: Path) -> tuple[float, float]:
    """Lay kich thuoc model bang Path.stat, khong load joblib."""
    if not path.exists():
        return (np.nan, np.nan)
    size_bytes = float(path.stat().st_size)
    return (size_bytes, size_bytes / (1024.0 * 1024.0))


def copy_confusion_from_row(row: pd.Series, source_name: str) -> dict[str, int]:
    """Lay confusion matrix TN/FP/FN/TP tu mot dong report."""
    return {
        "TN": require_int(row, "TN", source_name),
        "FP": require_int(row, "FP", source_name),
        "FN": require_int(row, "FN", source_name),
        "TP": require_int(row, "TP", source_name),
    }


def assert_confusion_rows_match(
    metrics_row: pd.Series,
    cm_row: pd.Series,
    source_name: str,
) -> None:
    """Doi chieu confusion matrix giua metrics CSV va confusion matrix CSV."""
    metrics_cm = copy_confusion_from_row(metrics_row, f"{source_name} metrics")
    cm = copy_confusion_from_row(cm_row, f"{source_name} confusion_matrix")
    if metrics_cm != cm:
        raise ValueError(f"Confusion matrix khong khop cho {source_name}: {metrics_cm} != {cm}")


def build_row_from_metrics(
    *,
    output_model: str,
    model_family: str,
    threshold: float | None,
    threshold_selection: str,
    source_row: pd.Series,
    source_name: str,
    validation_rows: int | None = None,
    roc_auc: float | None = None,
    average_precision: float | None = None,
) -> dict[str, Any]:
    """Tao mot dong comparison tu metrics va confusion matrix co san."""
    row: dict[str, Any] = {
        "model": output_model,
        "model_family": model_family,
        "threshold": np.nan if threshold is None else float(threshold),
        "threshold_selection": threshold_selection,
    }

    for metric in PROBABILITY_METRICS:
        if metric == "roc_auc" and roc_auc is not None:
            row[metric] = float(roc_auc)
        elif metric == "average_precision" and average_precision is not None:
            row[metric] = float(average_precision)
        else:
            row[metric] = require_number(source_row, metric, source_name)

    row["matthews_corrcoef"] = require_number(source_row, "matthews_corrcoef", source_name)
    row.update(copy_confusion_from_row(source_row, source_name))
    row["validation_rows"] = (
        int(validation_rows)
        if validation_rows is not None
        else require_int(source_row, "validation_rows", source_name)
    )
    return row


def load_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Doc tat ca report nguon can thiet."""
    baseline_required = [
        "model",
        *PROBABILITY_METRICS,
        "matthews_corrcoef",
        "TN",
        "FP",
        "FN",
        "TP",
        "fit_scaler_seconds",
        "train_seconds",
        "model_inference_seconds",
        "validation_total_seconds",
        "flows_per_second",
        "epochs",
        "train_rows",
        "validation_rows",
    ]
    baseline_cm_required = ["model", "TN", "FP", "FN", "TP"]
    recommendation_required = [
        "strategy",
        "threshold",
        "accuracy",
        "precision_attack",
        "recall_attack",
        "f1_attack",
        "specificity",
        "false_positive_rate",
        "false_negative_rate",
        "matthews_corrcoef",
        "TN",
        "FP",
        "FN",
        "TP",
    ]
    hgb_required = [
        "model",
        *PROBABILITY_METRICS,
        "matthews_corrcoef",
        "TN",
        "FP",
        "FN",
        "TP",
        "sampling_seconds",
        "training_seconds",
        "model_inference_seconds",
        "validation_total_seconds",
        "flows_per_second",
        "n_iter",
        "train_sample_rows",
        "validation_rows",
    ]

    baseline_metrics = load_csv(BASELINE_METRICS_PATH, baseline_required)
    baseline_cm = load_csv(BASELINE_CM_PATH, baseline_cm_required)
    recommendations = load_csv(SGD_RECOMMENDATIONS_PATH, recommendation_required)
    hgb_metrics = load_csv(HGB_METRICS_PATH, hgb_required)
    hgb_cm = load_csv(HGB_CM_PATH, baseline_cm_required)
    return baseline_metrics, baseline_cm, recommendations, hgb_metrics, hgb_cm


def build_comparison_table(
    baseline_metrics: pd.DataFrame,
    baseline_cm: pd.DataFrame,
    recommendations: pd.DataFrame,
    hgb_metrics: pd.DataFrame,
    hgb_cm: pd.DataFrame,
) -> pd.DataFrame:
    """Tao bang so sanh gom dung bon cau hinh validation."""
    dummy_row = require_single_row(
        baseline_metrics, BASELINE_METRICS_PATH, "model", "dummy_majority"
    )
    dummy_cm = require_single_row(baseline_cm, BASELINE_CM_PATH, "model", "dummy_majority")
    sgd_row = require_single_row(baseline_metrics, BASELINE_METRICS_PATH, "model", "sgd_logistic")
    sgd_cm = require_single_row(baseline_cm, BASELINE_CM_PATH, "model", "sgd_logistic")
    best_f1_row = require_single_row(
        recommendations, SGD_RECOMMENDATIONS_PATH, "strategy", "best_f1"
    )
    hgb_row = require_single_row(
        hgb_metrics, HGB_METRICS_PATH, "model", "hist_gradient_boosting"
    )
    hgb_cm_row = require_single_row(
        hgb_cm, HGB_CM_PATH, "model", "hist_gradient_boosting"
    )

    assert_confusion_rows_match(dummy_row, dummy_cm, "dummy_majority")
    assert_confusion_rows_match(sgd_row, sgd_cm, "sgd_logistic")
    assert_confusion_rows_match(hgb_row, hgb_cm_row, "hist_gradient_boosting")

    sgd_validation_rows = require_int(sgd_row, "validation_rows", "sgd_logistic baseline")
    best_f1_threshold = require_number(best_f1_row, "threshold", "sgd best_f1")
    best_f1_validation_rows = sum(copy_confusion_from_row(best_f1_row, "sgd best_f1").values())
    best_f1_name = f"sgd_logistic_threshold_{format_threshold_for_name(best_f1_threshold)}"

    rows = [
        build_row_from_metrics(
            output_model="dummy_majority",
            model_family="dummy",
            threshold=None,
            threshold_selection="not_applicable",
            source_row=dummy_row,
            source_name="dummy_majority",
        ),
        build_row_from_metrics(
            output_model="sgd_logistic_threshold_0.50",
            model_family="linear",
            threshold=0.5,
            threshold_selection="default",
            source_row=sgd_row,
            source_name="sgd_logistic threshold 0.50",
        ),
        build_row_from_metrics(
            output_model=best_f1_name,
            model_family="linear",
            threshold=best_f1_threshold,
            threshold_selection="best_f1_on_validation",
            source_row=best_f1_row,
            source_name="sgd_logistic best_f1 recommendation",
            validation_rows=best_f1_validation_rows,
            roc_auc=require_number(sgd_row, "roc_auc", "sgd_logistic baseline"),
            average_precision=require_number(
                sgd_row, "average_precision", "sgd_logistic baseline"
            ),
        ),
        build_row_from_metrics(
            output_model="hist_gradient_boosting_threshold_0.50",
            model_family="tree_boosting",
            threshold=0.5,
            threshold_selection="default",
            source_row=hgb_row,
            source_name="hist_gradient_boosting threshold 0.50",
        ),
    ]

    comparison = pd.DataFrame(rows, columns=COMPARISON_COLUMNS)
    if best_f1_validation_rows != sgd_validation_rows:
        raise ValueError(
            "Tong TN+FP+FN+TP cua SGD best_f1 khong bang validation_rows cua baseline SGD."
        )
    return comparison


def build_efficiency_table(
    comparison: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
    hgb_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Tao bang hieu nang tu report san co va kich thuoc model."""
    sgd_row = require_single_row(baseline_metrics, BASELINE_METRICS_PATH, "model", "sgd_logistic")
    hgb_row = require_single_row(
        hgb_metrics, HGB_METRICS_PATH, "model", "hist_gradient_boosting"
    )
    sgd_size_bytes, sgd_size_mb = model_size(SGD_MODEL_PATH)
    hgb_size_bytes, hgb_size_mb = model_size(HGB_MODEL_PATH)

    sgd_fit_scaler_seconds = require_number(
        sgd_row, "fit_scaler_seconds", "sgd efficiency"
    )
    sgd_train_seconds = require_number(sgd_row, "train_seconds", "sgd efficiency")

    sgd_efficiency = {
        "training_data_rows": require_int(sgd_row, "train_rows", "sgd efficiency"),
        "sampling_seconds": 0.0,
        "fit_or_training_seconds": sgd_fit_scaler_seconds + sgd_train_seconds,
        "model_inference_seconds": require_number(
            sgd_row, "model_inference_seconds", "sgd efficiency"
        ),
        "validation_total_seconds": require_number(
            sgd_row, "validation_total_seconds", "sgd efficiency"
        ),
        "flows_per_second": require_number(sgd_row, "flows_per_second", "sgd efficiency"),
        "n_iter_or_epochs": require_int(sgd_row, "epochs", "sgd efficiency"),
        "model_size_bytes": sgd_size_bytes,
        "model_size_mb": sgd_size_mb,
    }
    hgb_efficiency = {
        "training_data_rows": require_int(hgb_row, "train_sample_rows", "hgb efficiency"),
        "sampling_seconds": require_number(hgb_row, "sampling_seconds", "hgb efficiency"),
        "fit_or_training_seconds": require_number(
            hgb_row, "training_seconds", "hgb efficiency"
        ),
        "model_inference_seconds": require_number(
            hgb_row, "model_inference_seconds", "hgb efficiency"
        ),
        "validation_total_seconds": require_number(
            hgb_row, "validation_total_seconds", "hgb efficiency"
        ),
        "flows_per_second": require_number(hgb_row, "flows_per_second", "hgb efficiency"),
        "n_iter_or_epochs": require_int(hgb_row, "n_iter", "hgb efficiency"),
        "model_size_bytes": hgb_size_bytes,
        "model_size_mb": hgb_size_mb,
    }

    rows: list[dict[str, Any]] = []
    for model in comparison["model"]:
        if model == "dummy_majority":
            values = {
                "training_data_rows": 0,
                "sampling_seconds": 0.0,
                "fit_or_training_seconds": 0.0,
                "model_inference_seconds": 0.0,
                "validation_total_seconds": 0.0,
                "flows_per_second": np.nan,
                "n_iter_or_epochs": 0,
                "model_size_bytes": np.nan,
                "model_size_mb": np.nan,
            }
        elif model.startswith("sgd_logistic_threshold_"):
            values = sgd_efficiency
        elif model == "hist_gradient_boosting_threshold_0.50":
            values = hgb_efficiency
        else:
            raise ValueError(f"Model khong duoc ho tro trong bang efficiency: {model}")
        rows.append({"model": model, **values})

    return pd.DataFrame(rows, columns=EFFICIENCY_COLUMNS)


def validate_comparison(comparison: pd.DataFrame) -> None:
    """Kiem tra cac rang buoc bat buoc cua bang so sanh."""
    if len(comparison) != 4:
        raise ValueError(f"Bang comparison phai co dung 4 dong, hien co {len(comparison)}.")

    dummy_rows = comparison[comparison["model"] == "dummy_majority"]
    if len(dummy_rows) != 1:
        raise ValueError("Bang comparison phai co dung 1 dong dummy_majority.")
    dummy_row = dummy_rows.iloc[0]
    if not pd.isna(dummy_row["threshold"]):
        raise ValueError("dummy_majority phai co threshold=NaN vi khong dung threshold.")
    if dummy_row["threshold_selection"] != "not_applicable":
        raise ValueError('dummy_majority phai co threshold_selection="not_applicable".')

    validation_rows_values = comparison["validation_rows"].astype(int).unique()
    if len(validation_rows_values) != 1:
        raise ValueError(f"Cac cau hinh khong cung validation_rows: {validation_rows_values}.")

    expected_validation_rows = int(validation_rows_values[0])
    for _, row in comparison.iterrows():
        model = str(row["model"])
        confusion_total = int(row["TN"]) + int(row["FP"]) + int(row["FN"]) + int(row["TP"])
        if confusion_total != expected_validation_rows:
            raise ValueError(
                f"{model} co TN+FP+FN+TP={confusion_total}, "
                f"khong bang validation_rows={expected_validation_rows}."
            )

        for metric in PROBABILITY_METRICS:
            value = float(row[metric])
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{model} co {metric} ngoai [0, 1]: {value}.")

        mcc = float(row["matthews_corrcoef"])
        if not np.isfinite(mcc) or not -1.0 <= mcc <= 1.0:
            raise ValueError(f"{model} co MCC ngoai [-1, 1]: {mcc}.")

        if model == "dummy_majority":
            continue

        if pd.isna(row["threshold"]):
            raise ValueError(f"{model} khong duoc co threshold NaN.")
        threshold = float(row["threshold"])
        if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(f"{model} co threshold ngoai [0, 1]: {threshold}.")

    sgd_rows = comparison[comparison["model"].str.startswith("sgd_logistic_threshold_")]
    if len(sgd_rows) != 2:
        raise ValueError("Bang comparison phai co dung 2 dong SGD.")
    if sgd_rows["roc_auc"].nunique() != 1 or sgd_rows["average_precision"].nunique() != 1:
        raise ValueError("Hai dong SGD phai co ROC-AUC va Average Precision giong nhau.")


def validate_efficiency(efficiency: pd.DataFrame) -> None:
    """Kiem tra nhanh bang hieu nang."""
    if list(efficiency.columns) != EFFICIENCY_COLUMNS:
        raise ValueError("Bang efficiency khong dung thu tu/cot yeu cau.")
    if len(efficiency) != 4:
        raise ValueError("Bang efficiency phai co dung 4 dong.")

    non_dummy = efficiency[efficiency["model"] != "dummy_majority"]
    for column in [
        "training_data_rows",
        "sampling_seconds",
        "fit_or_training_seconds",
        "model_inference_seconds",
        "validation_total_seconds",
        "flows_per_second",
        "n_iter_or_epochs",
    ]:
        if non_dummy[column].isna().any():
            raise ValueError(f"Bang efficiency co NaN bat thuong o cot {column}.")

    train_rows = pd.to_numeric(non_dummy["training_data_rows"], errors="coerce")
    if train_rows.isna().any() or (train_rows <= 0).any():
        raise ValueError("SGD va HGB phai co training_data_rows > 0.")

    for column in [
        "sampling_seconds",
        "fit_or_training_seconds",
        "model_inference_seconds",
        "validation_total_seconds",
    ]:
        values = pd.to_numeric(efficiency[column], errors="coerce")
        if values.isna().any() or (values < 0).any():
            raise ValueError(f"Cot thoi gian {column} phai hop le va khong am.")

    model_size_values = pd.to_numeric(efficiency["model_size_bytes"], errors="coerce").dropna()
    if (model_size_values < 0).any():
        raise ValueError("model_size_bytes khong duoc am khi joblib ton tai.")
    model_size_mb_values = pd.to_numeric(efficiency["model_size_mb"], errors="coerce").dropna()
    if (model_size_mb_values < 0).any():
        raise ValueError("model_size_mb khong duoc am khi joblib ton tai.")

    sgd_rows = efficiency[efficiency["model"].str.startswith("sgd_logistic_threshold_")]
    if len(sgd_rows) != 2:
        raise ValueError("Bang efficiency phai co dung 2 dong SGD.")

    shared_sgd_columns = [
        "fit_or_training_seconds",
        "model_inference_seconds",
        "validation_total_seconds",
        "flows_per_second",
        "n_iter_or_epochs",
        "model_size_bytes",
        "model_size_mb",
    ]
    for column in shared_sgd_columns:
        if sgd_rows[column].nunique(dropna=False) != 1:
            raise ValueError(f"Hai dong SGD phai co cung gia tri o cot {column}.")


def chart_labels(comparison: pd.DataFrame) -> list[str]:
    """Nhan ngan cho bieu do."""
    labels: list[str] = []
    for _, row in comparison.iterrows():
        model = str(row["model"])
        threshold = float(row["threshold"])
        if model == "dummy_majority":
            labels.append("Dummy")
        elif model.startswith("sgd_logistic_threshold_"):
            labels.append(f"SGD {format_threshold_for_name(threshold)}")
        elif model.startswith("hist_gradient_boosting"):
            labels.append("HGB 0.50")
        else:
            labels.append(model)
    return labels


def write_metric_comparison_plot(comparison: pd.DataFrame) -> None:
    """Ve grouped bar cho precision, recall, F1 va MCC."""
    labels = chart_labels(comparison)
    metrics = ["precision_attack", "recall_attack", "f1_attack", "matthews_corrcoef"]
    metric_labels = ["Precision", "Recall", "F1", "MCC"]
    x = np.arange(len(labels))
    width = 0.18

    fig, ax = plt.subplots(figsize=(11, 6))
    for index, (metric, metric_label) in enumerate(zip(metrics, metric_labels)):
        offset = (index - 1.5) * width
        ax.bar(x + offset, comparison[metric].astype(float), width, label=metric_label)

    ax.set_title("Validation metrics comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(METRICS_FIGURE_PATH, dpi=160)
    plt.close(fig)


def write_error_comparison_plot(comparison: pd.DataFrame) -> None:
    """Ve so sanh False Positive va False Negative voi truc y log."""
    labels = chart_labels(comparison)
    x = np.arange(len(labels))
    width = 0.36
    fp_values = comparison["FP"].astype(int).to_numpy()
    fn_values = comparison["FN"].astype(int).to_numpy()

    fig, ax = plt.subplots(figsize=(11, 6))
    fp_bars = ax.bar(x - width / 2, fp_values, width, label="False Positive")
    fn_bars = ax.bar(x + width / 2, fn_values, width, label="False Negative")

    ax.set_title("Validation error counts comparison")
    ax.set_ylabel("Rows (symlog scale)")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.25, which="both")

    for bars in (fp_bars, fn_bars):
        for bar in bars:
            height = int(bar.get_height())
            ax.annotate(
                f"{height:,}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(ERRORS_FIGURE_PATH, dpi=160)
    plt.close(fig)


def write_markdown_report(comparison: pd.DataFrame) -> None:
    """Ghi bang Markdown ngan phuc vu bao cao mon hoc."""
    markdown_rows = []
    for _, row in comparison.iterrows():
        markdown_rows.append(
            {
                "Model": row["model"],
                "Threshold": "N/A" if pd.isna(row["threshold"]) else f"{float(row['threshold']):.4f}",
                "Accuracy": f"{float(row['accuracy']):.4f}",
                "Precision": f"{float(row['precision_attack']):.4f}",
                "Recall": f"{float(row['recall_attack']):.4f}",
                "F1": f"{float(row['f1_attack']):.4f}",
                "FPR": f"{float(row['false_positive_rate']):.4f}",
                "MCC": f"{float(row['matthews_corrcoef']):.4f}",
                "FP": int(row["FP"]),
                "FN": int(row["FN"]),
            }
        )

    best_f1_row = comparison[comparison["threshold_selection"] == "best_f1_on_validation"]
    if len(best_f1_row) != 1:
        raise ValueError("Khong tim thay dung 1 dong best_f1_on_validation.")
    best_threshold = float(best_f1_row.iloc[0]["threshold"])

    markdown_table = [
        "| Model | Threshold | Accuracy | Precision | Recall | F1 | FPR | MCC | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in markdown_rows:
        markdown_table.append(
            "| "
            + " | ".join(
                [
                    str(row["Model"]),
                    str(row["Threshold"]),
                    str(row["Accuracy"]),
                    str(row["Precision"]),
                    str(row["Recall"]),
                    str(row["F1"]),
                    str(row["FPR"]),
                    str(row["MCC"]),
                    str(row["FP"]),
                    str(row["FN"]),
                ]
            )
            + " |"
        )

    markdown = [
        "# Validation Model Comparison",
        "",
        *markdown_table,
        "",
        "Notes:",
        (
            f"- SGD threshold {format_threshold_for_name(best_threshold)} is selected "
            "by best F1 on validation."
        ),
        "- HGB evaluated on random stratified validation split.",
        "- These results do not prove generalization to new day/source.",
        "- Test split not used.",
        "",
    ]
    MARKDOWN_PATH.write_text("\n".join(markdown), encoding="utf-8")


def write_outputs(comparison: pd.DataFrame, efficiency: pd.DataFrame) -> None:
    """Ghi CSV, Markdown va bieu do tong hop."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(COMPARISON_PATH, index=False)
    efficiency.to_csv(EFFICIENCY_PATH, index=False)
    write_metric_comparison_plot(comparison)
    write_error_comparison_plot(comparison)
    write_markdown_report(comparison)


def print_short_table(comparison: pd.DataFrame) -> None:
    """In bang ngan khi chay script sau nay."""
    columns = [
        "model",
        "threshold",
        "precision_attack",
        "recall_attack",
        "f1_attack",
        "false_positive_rate",
        "matthews_corrcoef",
        "FP",
        "FN",
    ]
    print("\nValidation model comparison:")
    print(comparison[columns].to_string(index=False))


def main() -> None:
    """Entry point."""
    load_metadata(SGD_METADATA_PATH, "sgd_logistic_baseline")
    load_metadata(HGB_METADATA_PATH, "hist_gradient_boosting")

    baseline_metrics, baseline_cm, recommendations, hgb_metrics, hgb_cm = load_sources()
    comparison = build_comparison_table(
        baseline_metrics,
        baseline_cm,
        recommendations,
        hgb_metrics,
        hgb_cm,
    )
    validate_comparison(comparison)

    efficiency = build_efficiency_table(comparison, baseline_metrics, hgb_metrics)
    validate_efficiency(efficiency)

    write_outputs(comparison, efficiency)
    print_short_table(comparison)
    print(f"\nWrote: {COMPARISON_PATH}")
    print(f"Wrote: {EFFICIENCY_PATH}")
    print(f"Wrote: {MARKDOWN_PATH}")
    print(f"Wrote: {METRICS_FIGURE_PATH}")
    print(f"Wrote: {ERRORS_FIGURE_PATH}")


if __name__ == "__main__":
    main()

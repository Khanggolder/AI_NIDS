"""Tong hop ket qua HGB source-holdout cho 8 fold.

Script nay chi doc cac report da co trong reports/source_holdout va mot so
report tong quan. Khong doc Parquet, khong load joblib, khong train va khong
predict lai.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
SOURCE_HOLDOUT_DIR = REPORTS_DIR / "source_holdout"
FIGURES_DIR = SOURCE_HOLDOUT_DIR / "figures"

FOLD_PLAN_PATH = REPORTS_DIR / "source_holdout_fold_plan.csv"
LABEL_COVERAGE_PATH = REPORTS_DIR / "source_holdout_label_coverage.csv"
TRAIN_SOURCE_SUMMARY_PATH = REPORTS_DIR / "train_source_summary.csv"
HGB_RANDOM_METRICS_PATH = REPORTS_DIR / "hgb_validation_metrics.csv"

FOLD_SUMMARY_PATH = SOURCE_HOLDOUT_DIR / "source_holdout_fold_summary.csv"
AGGREGATE_PATH = SOURCE_HOLDOUT_DIR / "source_holdout_aggregate_metrics.csv"
PER_LABEL_SUMMARY_PATH = SOURCE_HOLDOUT_DIR / "source_holdout_per_label_summary.csv"
UNSEEN_SUMMARY_PATH = SOURCE_HOLDOUT_DIR / "unseen_attack_detection_summary.csv"
RANDOM_COMPARISON_PATH = SOURCE_HOLDOUT_DIR / "random_vs_source_holdout_comparison.csv"
MARKDOWN_PATH = SOURCE_HOLDOUT_DIR / "source_holdout_summary.md"

FIG_RECALL_FPR = FIGURES_DIR / "source_holdout_fold_recall_fpr.png"
FIG_UNSEEN_BY_LABEL = FIGURES_DIR / "unseen_attack_detection_by_label.png"
FIG_RANDOM_VS_SOURCE = FIGURES_DIR / "random_vs_source_holdout_metrics.png"
FIG_ERROR_COUNTS = FIGURES_DIR / "source_holdout_error_counts.png"

EXPECTED_FOLD_COUNT = 8
TRAIN_SAMPLE_ROWS = 500_000
THRESHOLD = 0.5

METADATA_FALSE_FLAGS = [
    "validation_used",
    "test_used",
    "holdout_used_for_training",
    "holdout_used_for_early_stopping",
    "holdout_used_for_threshold_selection",
]

FOLD_LABELS = [
    "DDoS",
    "PortScan",
    "Bot",
    "Monday",
    "Infiltration",
    "WebAttacks",
    "Patator",
    "Wednesday",
]

FOLD_SUMMARY_COLUMNS = [
    "fold_index",
    "holdout_source",
    "holdout_rows",
    "holdout_benign_rows",
    "holdout_attack_rows",
    "attack_prevalence",
    "supports_binary_metrics",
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
    "n_iter",
    "metadata_pass_seconds",
    "feature_fill_seconds",
    "training_seconds",
    "inference_seconds",
    "holdout_total_evaluation_seconds",
    "flows_per_second",
]


def read_csv(path: Path, required_columns: list[str]) -> pd.DataFrame:
    """Doc CSV va kiem tra cot bat buoc."""
    if not path.exists():
        raise FileNotFoundError(f"Thieu file nguon: {path}")
    df = pd.read_csv(path)
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{path} thieu cot: {missing}")
    return df


def require_int(value: Any, name: str) -> int:
    """Chuyen gia tri sang int ro rang."""
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number) or not float(number).is_integer():
        raise ValueError(f"{name} khong phai so nguyen: {value!r}")
    return int(number)


def require_float(value: Any, name: str) -> float:
    """Chuyen gia tri sang float ro rang."""
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        raise ValueError(f"{name} khong phai so thuc: {value!r}")
    return float(number)


def safe_divide(numerator: float, denominator: float) -> float:
    """Chia an toan, tra NaN neu mau bang 0."""
    return float(numerator / denominator) if denominator else float("nan")


def format_metric(value: Any, digits: int = 4) -> str:
    """Dinh dang metric cho Markdown, giu NaN thanh N/A."""
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.{digits}f}"


def format_int(value: Any) -> str:
    """Dinh dang so nguyen co dau phay."""
    return f"{int(value):,}"


def find_fold_files(kind: str, suffix: str) -> dict[int, Path]:
    """Tim dung 8 file fold theo suffix va map theo fold_index."""
    pattern = re.compile(r"fold_(\d{2})_.+_" + re.escape(suffix) + r"$")
    files: dict[int, Path] = {}
    for path in SOURCE_HOLDOUT_DIR.glob(f"fold_*_{suffix}"):
        if suffix == "metrics.csv" and path.name.endswith("_per_label_metrics.csv"):
            continue
        match = pattern.match(path.name)
        if not match:
            continue
        fold_index = int(match.group(1))
        if fold_index in files:
            raise ValueError(f"Trung file {kind} cho fold {fold_index}: {path}")
        files[fold_index] = path

    expected = set(range(1, EXPECTED_FOLD_COUNT + 1))
    if set(files) != expected:
        raise ValueError(
            f"{kind} phai co fold 1-8. Co={sorted(files)}, thieu={sorted(expected-set(files))}."
        )
    return files


def load_source_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Doc cac report nguon phuc vu tong hop."""
    fold_plan = read_csv(
        FOLD_PLAN_PATH,
        [
            "holdout_source",
            "holdout_rows",
            "holdout_benign_rows",
            "holdout_attack_rows",
            "supports_binary_metrics",
            "remaining_train_rows",
            "remaining_benign_rows",
            "remaining_attack_rows",
        ],
    )
    coverage = read_csv(
        LABEL_COVERAGE_PATH,
        ["holdout_source", "Label", "BinaryLabel", "holdout_rows", "coverage_type"],
    )
    source_summary = read_csv(
        TRAIN_SOURCE_SUMMARY_PATH,
        ["SourceFile", "rows", "benign_rows", "attack_rows"],
    )
    random_metrics = read_csv(
        HGB_RANDOM_METRICS_PATH,
        [
            "model",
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
            "validation_rows",
        ],
    )
    if len(fold_plan) != EXPECTED_FOLD_COUNT:
        raise ValueError(f"Fold plan phai co 8 dong, hien co {len(fold_plan)}.")
    return fold_plan, coverage, source_summary, random_metrics


def load_one_fold(
    fold_index: int,
    paths: dict[str, dict[int, Path]],
    fold_plan_row: pd.Series,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Doc va kiem tra mot fold tu 5 artifact."""
    metrics = read_csv(paths["metrics"][fold_index], [
        "fold_index",
        "holdout_source",
        "threshold",
        "supports_binary_metrics",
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
        "train_sample_rows",
        "holdout_rows",
        "n_iter",
        "metadata_pass_seconds",
        "feature_fill_seconds",
        "training_seconds",
        "inference_seconds",
        "holdout_total_evaluation_seconds",
        "flows_per_second",
    ])
    if len(metrics) != 1:
        raise ValueError(f"Metrics fold {fold_index} phai co dung 1 dong.")
    row = metrics.iloc[0].to_dict()
    if require_int(row["fold_index"], "metrics fold_index") != fold_index:
        raise ValueError(f"fold_index trong metrics khong khop file fold {fold_index}.")

    confusion = read_csv(paths["confusion"][fold_index], [
        "fold_index",
        "holdout_source",
        "TN",
        "FP",
        "FN",
        "TP",
        "holdout_rows",
    ])
    if len(confusion) != 1:
        raise ValueError(f"Confusion fold {fold_index} phai co dung 1 dong.")
    cm = confusion.iloc[0]

    per_label = read_csv(paths["per_label"][fold_index], [
        "fold_index",
        "holdout_source",
        "Label",
        "BinaryLabel",
        "coverage_type",
        "rows",
        "predicted_benign_rows",
        "predicted_attack_rows",
        "correct_rows",
        "error_rows",
        "attack_detection_rate",
        "benign_false_positive_rate",
    ])
    training_summary = read_csv(paths["training"][fold_index], [
        "fold_index",
        "holdout_source",
        "scope",
        "rows",
        "benign_rows",
        "attack_rows",
    ])

    metadata = json.loads(paths["metadata"][fold_index].read_text(encoding="utf-8"))
    for flag in METADATA_FALSE_FLAGS:
        if metadata.get(flag) is not False:
            raise ValueError(f"Fold {fold_index} metadata flag {flag} phai false.")
    if not math.isclose(float(metadata.get("threshold")), THRESHOLD, abs_tol=1e-12):
        raise ValueError(f"Fold {fold_index} metadata threshold khong bang 0.5.")

    holdout_source = str(fold_plan_row["holdout_source"])
    if str(row["holdout_source"]) != holdout_source:
        raise ValueError(f"Fold {fold_index} holdout_source khong khop fold plan.")
    if str(cm["holdout_source"]) != holdout_source:
        raise ValueError(f"Fold {fold_index} confusion holdout_source khong khop.")
    if metadata.get("holdout_source") != holdout_source:
        raise ValueError(f"Fold {fold_index} metadata holdout_source khong khop.")

    if not math.isclose(require_float(row["threshold"], "threshold"), THRESHOLD, abs_tol=1e-12):
        raise ValueError(f"Fold {fold_index} metrics threshold khong bang 0.5.")
    if require_int(row["train_sample_rows"], "train_sample_rows") != TRAIN_SAMPLE_ROWS:
        raise ValueError(f"Fold {fold_index} train_sample_rows khong bang 500000.")

    for column in ["TN", "FP", "FN", "TP", "holdout_rows"]:
        if require_int(row[column], f"metrics {column}") != require_int(cm[column], f"cm {column}"):
            raise ValueError(f"Fold {fold_index} confusion matrix khong khop metrics cot {column}.")

    tn, fp, fn, tp = (require_int(row[x], x) for x in ["TN", "FP", "FN", "TP"])
    holdout_rows = require_int(row["holdout_rows"], "holdout_rows")
    if tn + fp + fn + tp != holdout_rows:
        raise ValueError(f"Fold {fold_index} TN+FP+FN+TP khong bang holdout_rows.")

    expected_holdout = require_int(fold_plan_row["holdout_rows"], "fold_plan holdout_rows")
    expected_benign = require_int(fold_plan_row["holdout_benign_rows"], "fold_plan benign")
    expected_attack = require_int(fold_plan_row["holdout_attack_rows"], "fold_plan attack")
    if holdout_rows != expected_holdout or tn + fp != expected_benign or fn + tp != expected_attack:
        raise ValueError(f"Fold {fold_index} row/class counts khong khop fold plan.")

    if int(per_label["rows"].sum()) != holdout_rows:
        raise ValueError(f"Fold {fold_index} per-label rows khong bang holdout_rows.")
    if per_label[["fold_index", "holdout_source", "Label", "BinaryLabel"]].duplicated().any():
        raise ValueError(f"Fold {fold_index} per-label bi trung khoa.")

    scopes = set(training_summary["scope"])
    if scopes != {"remaining_train", "sampled_train", "holdout"}:
        raise ValueError(f"Fold {fold_index} training_summary thieu scope: {scopes}")
    holdout_scope = training_summary[training_summary["scope"] == "holdout"].iloc[0]
    if require_int(holdout_scope["rows"], "summary holdout rows") != holdout_rows:
        raise ValueError(f"Fold {fold_index} training_summary holdout rows khong khop.")

    row["holdout_benign_rows"] = expected_benign
    row["holdout_attack_rows"] = expected_attack
    return row, per_label, training_summary


def load_all_folds(
    fold_plan: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load va validate toan bo 8 fold."""
    paths = {
        "metrics": find_fold_files("metrics", "metrics.csv"),
        "confusion": find_fold_files("confusion", "confusion_matrix.csv"),
        "per_label": find_fold_files("per-label", "per_label_metrics.csv"),
        "training": find_fold_files("training summary", "training_summary.csv"),
        "metadata": find_fold_files("metadata", "metadata.json"),
    }
    rows: list[dict[str, Any]] = []
    per_label_parts: list[pd.DataFrame] = []
    training_parts: list[pd.DataFrame] = []
    for fold_index in range(1, EXPECTED_FOLD_COUNT + 1):
        row, per_label, training_summary = load_one_fold(
            fold_index,
            paths,
            fold_plan.iloc[fold_index - 1],
        )
        rows.append(row)
        per_label_parts.append(per_label)
        training_parts.append(training_summary)

    fold_metrics = pd.DataFrame(rows).sort_values("fold_index").reset_index(drop=True)
    per_label = pd.concat(per_label_parts, ignore_index=True)
    training_summary = pd.concat(training_parts, ignore_index=True)
    if set(fold_metrics["fold_index"].astype(int)) != set(range(1, EXPECTED_FOLD_COUNT + 1)):
        raise ValueError("Moi fold_index 1-8 phai xuat hien dung mot lan.")
    return fold_metrics, per_label, training_summary


def build_fold_summary(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Tao bang tong hop tung fold."""
    df = fold_metrics.copy()
    df["holdout_rows"] = df["holdout_rows"].astype(int)
    df["holdout_benign_rows"] = df["holdout_benign_rows"].astype(int)
    df["holdout_attack_rows"] = df["holdout_attack_rows"].astype(int)
    df["attack_prevalence"] = df["holdout_attack_rows"] / df["holdout_rows"]
    df = df[FOLD_SUMMARY_COLUMNS].sort_values("fold_index").reset_index(drop=True)
    return df


def micro_mcc(tn: int, fp: int, fn: int, tp: int) -> float:
    """Tinh MCC tu tong confusion matrix."""
    numerator = tp * tn - fp * fn
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return numerator / denominator if denominator else float("nan")


def build_aggregate_metrics(fold_summary: pd.DataFrame) -> pd.DataFrame:
    """Tinh micro, macro va weighted metrics cho 8 fold."""
    total_tn = int(fold_summary["TN"].sum())
    total_fp = int(fold_summary["FP"].sum())
    total_fn = int(fold_summary["FN"].sum())
    total_tp = int(fold_summary["TP"].sum())
    total_rows = int(fold_summary["holdout_rows"].sum())
    total_benign = int(fold_summary["holdout_benign_rows"].sum())
    total_attack = int(fold_summary["holdout_attack_rows"].sum())
    mixed = fold_summary[fold_summary["supports_binary_metrics"].astype(bool)].copy()

    micro_precision = safe_divide(total_tp, total_tp + total_fp)
    micro_recall = safe_divide(total_tp, total_tp + total_fn)
    weighted_recall = safe_divide(total_tp, total_attack)
    if not math.isclose(micro_recall, weighted_recall, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Micro recall va weighted recall khong khop.")

    weighted_f1 = np.average(
        mixed["f1_attack"].astype(float),
        weights=mixed["holdout_attack_rows"].astype(float),
    )

    row = {
        "evaluation_name": "hgb_source_holdout_8_folds",
        "fold_count": EXPECTED_FOLD_COUNT,
        "mixed_fold_count": int(len(mixed)),
        "benign_only_fold_count": int(EXPECTED_FOLD_COUNT - len(mixed)),
        "total_holdout_rows": total_rows,
        "total_benign_rows": total_benign,
        "total_attack_rows": total_attack,
        "total_TN": total_tn,
        "total_FP": total_fp,
        "total_FN": total_fn,
        "total_TP": total_tp,
        "micro_accuracy": safe_divide(total_tn + total_tp, total_rows),
        "micro_precision_attack": micro_precision,
        "micro_recall_attack": micro_recall,
        "micro_f1_attack": safe_divide(2 * micro_precision * micro_recall, micro_precision + micro_recall),
        "micro_specificity": safe_divide(total_tn, total_tn + total_fp),
        "micro_false_positive_rate": safe_divide(total_fp, total_tn + total_fp),
        "micro_false_negative_rate": safe_divide(total_fn, total_fn + total_tp),
        "micro_matthews_corrcoef": micro_mcc(total_tn, total_fp, total_fn, total_tp),
        "macro_accuracy_all_folds": float(fold_summary["accuracy"].astype(float).mean()),
        "macro_specificity_all_folds": float(fold_summary["specificity"].astype(float).mean()),
        "macro_false_positive_rate_all_folds": float(
            fold_summary["false_positive_rate"].astype(float).mean()
        ),
        "macro_precision_attack_mixed_folds": float(mixed["precision_attack"].astype(float).mean()),
        "macro_recall_attack_mixed_folds": float(mixed["recall_attack"].astype(float).mean()),
        "macro_f1_attack_mixed_folds": float(mixed["f1_attack"].astype(float).mean()),
        "macro_roc_auc_mixed_folds": float(mixed["roc_auc"].astype(float).mean()),
        "macro_average_precision_mixed_folds": float(
            mixed["average_precision"].astype(float).mean()
        ),
        "macro_matthews_corrcoef_mixed_folds": float(
            mixed["matthews_corrcoef"].astype(float).mean()
        ),
        "weighted_recall_attack_by_attack_rows": weighted_recall,
        "weighted_f1_attack_by_attack_rows": float(weighted_f1),
    }
    return pd.DataFrame([row])


def validate_global_coverage(
    fold_summary: pd.DataFrame,
    per_label: pd.DataFrame,
    source_summary: pd.DataFrame,
) -> None:
    """Kiem tra 8 fold phu toan bo train dung mot lan."""
    train_rows = int(source_summary["rows"].sum())
    if train_rows != 1_761_542:
        raise ValueError(f"Tong train rows khong phai 1,761,542: {train_rows}")
    if int(fold_summary["holdout_rows"].sum()) != train_rows:
        raise ValueError("Tong holdout rows 8 fold khong bang train rows.")
    if int(fold_summary["holdout_benign_rows"].sum() + fold_summary["holdout_attack_rows"].sum()) != train_rows:
        raise ValueError("Tong benign+attack holdout khong bang train rows.")
    confusion_total = int((fold_summary[["TN", "FP", "FN", "TP"]].sum()).sum())
    if confusion_total != train_rows:
        raise ValueError("Tong TN+FP+FN+TP cua 8 fold khong bang train rows.")
    if int(per_label["rows"].sum()) != train_rows:
        raise ValueError("Tong per-label rows khong bang train rows.")

    fold_sources = set(fold_summary["holdout_source"])
    source_sources = set(source_summary["SourceFile"])
    if fold_sources != source_sources:
        raise ValueError("Tap SourceFile cua 8 holdout fold khong khop train_source_summary.")

    unseen_attack_rows = int(
        per_label[
            (per_label["BinaryLabel"].astype(int) == 1)
            & (per_label["coverage_type"] == "unseen_attack")
        ]["rows"].sum()
    )
    mixed_attack_rows = int(
        fold_summary[fold_summary["supports_binary_metrics"].astype(bool)]["holdout_attack_rows"].sum()
    )
    if unseen_attack_rows != mixed_attack_rows:
        raise ValueError("Tong unseen attack rows khong bang attack rows cua 7 mixed folds.")


def build_per_label_summary(per_label: pd.DataFrame) -> pd.DataFrame:
    """Concat co kiem soat per-label report cua 8 fold."""
    df = per_label.copy()
    df = df[
        [
            "fold_index",
            "holdout_source",
            "Label",
            "BinaryLabel",
            "coverage_type",
            "rows",
            "predicted_benign_rows",
            "predicted_attack_rows",
            "correct_rows",
            "error_rows",
            "attack_detection_rate",
            "benign_false_positive_rate",
        ]
    ].sort_values(["fold_index", "BinaryLabel", "rows"], ascending=[True, True, False])
    if df[["fold_index", "holdout_source", "Label", "BinaryLabel"]].duplicated().any():
        raise ValueError("Per-label summary bi trung khoa.")
    return df.reset_index(drop=True)


def build_unseen_summary(per_label_summary: pd.DataFrame) -> pd.DataFrame:
    """Tao bang detection rate cho unseen attack labels."""
    attacks = per_label_summary[
        (per_label_summary["BinaryLabel"].astype(int) == 1)
        & (per_label_summary["coverage_type"] == "unseen_attack")
    ].copy()
    attacks["detected_rows"] = attacks["predicted_attack_rows"].astype(int)
    attacks["missed_rows"] = attacks["predicted_benign_rows"].astype(int)
    attacks["detection_rate"] = attacks["detected_rows"] / attacks["rows"].astype(int)
    return attacks[
        [
            "fold_index",
            "holdout_source",
            "Label",
            "rows",
            "detected_rows",
            "missed_rows",
            "detection_rate",
        ]
    ].sort_values(["detection_rate", "rows"], ascending=[False, False]).reset_index(drop=True)


def build_random_comparison(
    random_metrics: pd.DataFrame,
    aggregate: pd.DataFrame,
) -> pd.DataFrame:
    """So sanh random validation co san voi source-holdout micro."""
    if len(random_metrics) != 1:
        raise ValueError("hgb_validation_metrics.csv phai co dung 1 dong.")
    random = random_metrics.iloc[0]
    agg = aggregate.iloc[0]
    rows = [
        {
            "evaluation": "random_stratified_validation",
            "rows": require_int(random["validation_rows"], "validation_rows"),
            "accuracy": require_float(random["accuracy"], "random accuracy"),
            "precision_attack": require_float(random["precision_attack"], "random precision"),
            "recall_attack": require_float(random["recall_attack"], "random recall"),
            "f1_attack": require_float(random["f1_attack"], "random f1"),
            "specificity": require_float(random["specificity"], "random specificity"),
            "false_positive_rate": require_float(random["false_positive_rate"], "random fpr"),
            "false_negative_rate": require_float(random["false_negative_rate"], "random fnr"),
            "matthews_corrcoef": require_float(random["matthews_corrcoef"], "random mcc"),
            "TN": require_int(random["TN"], "random TN"),
            "FP": require_int(random["FP"], "random FP"),
            "FN": require_int(random["FN"], "random FN"),
            "TP": require_int(random["TP"], "random TP"),
        },
        {
            "evaluation": "source_holdout_micro",
            "rows": require_int(agg["total_holdout_rows"], "source rows"),
            "accuracy": require_float(agg["micro_accuracy"], "source accuracy"),
            "precision_attack": require_float(agg["micro_precision_attack"], "source precision"),
            "recall_attack": require_float(agg["micro_recall_attack"], "source recall"),
            "f1_attack": require_float(agg["micro_f1_attack"], "source f1"),
            "specificity": require_float(agg["micro_specificity"], "source specificity"),
            "false_positive_rate": require_float(agg["micro_false_positive_rate"], "source fpr"),
            "false_negative_rate": require_float(agg["micro_false_negative_rate"], "source fnr"),
            "matthews_corrcoef": require_float(agg["micro_matthews_corrcoef"], "source mcc"),
            "TN": require_int(agg["total_TN"], "source TN"),
            "FP": require_int(agg["total_FP"], "source FP"),
            "FN": require_int(agg["total_FN"], "source FN"),
            "TP": require_int(agg["total_TP"], "source TP"),
        },
    ]
    return pd.DataFrame(rows)


def add_bar_labels(ax: Any, bars: Any, values: list[Any], as_percent: bool = False) -> None:
    """Ghi gia tri tren cot."""
    for bar, value in zip(bars, values):
        if pd.isna(value):
            continue
        text = f"{float(value):.3f}" if not as_percent else f"{float(value)*100:.2f}%"
        ax.annotate(
            text,
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0,
        )


def plot_recall_fpr(fold_summary: pd.DataFrame) -> None:
    """Ve recall va FPR theo fold voi 2 panel rieng."""
    x = np.arange(EXPECTED_FOLD_COUNT)
    recall = fold_summary["recall_attack"].astype(float).to_numpy()
    fpr = fold_summary["false_positive_rate"].astype(float).to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    mask = np.isfinite(recall)
    bars = axes[0].bar(x[mask], recall[mask], color="#3b82f6")
    add_bar_labels(axes[0], bars, recall[mask].tolist())
    for idx, value in enumerate(recall):
        if not np.isfinite(value):
            axes[0].text(idx, 0.03, "N/A", ha="center", va="bottom", fontsize=9)
    axes[0].set_title("Recall ATTACK theo source-holdout fold")
    axes[0].set_ylabel("Recall")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(axis="y", alpha=0.25)

    bars = axes[1].bar(x, fpr, color="#ef4444")
    add_bar_labels(axes[1], bars, fpr.tolist())
    axes[1].set_title("False Positive Rate theo source-holdout fold")
    axes[1].set_ylabel("FPR")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(FOLD_LABELS, rotation=20, ha="right")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_RECALL_FPR, dpi=160)
    plt.close(fig)


def plot_unseen_by_label(unseen: pd.DataFrame) -> None:
    """Ve detection rate theo unseen attack label."""
    df = unseen.sort_values(["detection_rate", "rows"], ascending=[True, True]).copy()
    labels = [f"{row.Label} ({int(row.rows):,})" for _, row in df.iterrows()]
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(y, df["detection_rate"].astype(float), color="#10b981")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Detection rate")
    ax.set_title("Detection rate cho attack label chưa từng thấy trong fold")
    ax.set_xlim(0, 1.05)
    for bar, (_, row) in zip(bars, df.iterrows()):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{row.detection_rate:.3f}",
            va="center",
            fontsize=8,
        )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_UNSEEN_BY_LABEL, dpi=160)
    plt.close(fig)


def plot_random_vs_source(random_compare: pd.DataFrame) -> None:
    """Ve so sanh random validation va source-holdout micro."""
    metrics = ["accuracy", "precision_attack", "recall_attack", "f1_attack", "matthews_corrcoef"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "MCC"]
    x = np.arange(len(labels))
    width = 0.35
    random_values = random_compare.iloc[0][metrics].astype(float).to_numpy()
    source_values = random_compare.iloc[1][metrics].astype(float).to_numpy()
    fig, ax = plt.subplots(figsize=(11, 6))
    b1 = ax.bar(x - width / 2, random_values, width, label="Random validation")
    b2 = ax.bar(x + width / 2, source_values, width, label="Source-holdout micro")
    add_bar_labels(ax, b1, random_values.tolist())
    add_bar_labels(ax, b2, source_values.tolist())
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Random validation so với source-holdout micro")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_RANDOM_VS_SOURCE, dpi=160)
    plt.close(fig)


def plot_error_counts(fold_summary: pd.DataFrame) -> None:
    """Ve FP va FN theo fold."""
    x = np.arange(EXPECTED_FOLD_COUNT)
    width = 0.36
    fp = fold_summary["FP"].astype(int).to_numpy()
    fn = fold_summary["FN"].astype(int).to_numpy()
    fig, ax = plt.subplots(figsize=(12, 6))
    b1 = ax.bar(x - width / 2, fp, width, label="FP", color="#f97316")
    b2 = ax.bar(x + width / 2, fn, width, label="FN", color="#6366f1")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(x)
    ax.set_xticklabels(FOLD_LABELS, rotation=20, ha="right")
    ax.set_ylabel("Rows (symlog)")
    ax.set_title("False Positive và False Negative theo fold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25, which="both")
    for bars, values in [(b1, fp), (b2, fn)]:
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{int(value):,}",
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )
    fig.tight_layout()
    fig.savefig(FIG_ERROR_COUNTS, dpi=160)
    plt.close(fig)


def write_figures(
    fold_summary: pd.DataFrame,
    unseen: pd.DataFrame,
    random_compare: pd.DataFrame,
) -> None:
    """Ghi tat ca bieu do."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_recall_fpr(fold_summary)
    plot_unseen_by_label(unseen)
    plot_random_vs_source(random_compare)
    plot_error_counts(fold_summary)


def markdown_table(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Tao Markdown table don gian."""
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return lines


def write_markdown(
    fold_summary: pd.DataFrame,
    unseen: pd.DataFrame,
    aggregate: pd.DataFrame,
    random_compare: pd.DataFrame,
) -> None:
    """Ghi report Markdown bang tieng Viet."""
    fold_rows = []
    for _, row in fold_summary.iterrows():
        fold_rows.append(
            {
                "Fold": int(row["fold_index"]),
                "Source": FOLD_LABELS[int(row["fold_index"]) - 1],
                "Holdout rows": format_int(row["holdout_rows"]),
                "Attack rows": format_int(row["holdout_attack_rows"]),
                "Precision": format_metric(row["precision_attack"]),
                "Recall": format_metric(row["recall_attack"]),
                "F1": format_metric(row["f1_attack"]),
                "FPR": format_metric(row["false_positive_rate"]),
                "MCC": format_metric(row["matthews_corrcoef"]),
                "FP": format_int(row["FP"]),
                "FN": format_int(row["FN"]),
            }
        )

    unseen_rows = []
    for _, row in unseen.iterrows():
        unseen_rows.append(
            {
                "Label": row["Label"],
                "Rows": format_int(row["rows"]),
                "Detected": format_int(row["detected_rows"]),
                "Missed": format_int(row["missed_rows"]),
                "Detection rate": format_metric(row["detection_rate"]),
            }
        )

    agg = aggregate.iloc[0]
    total_cm = (
        f"TN={format_int(agg['total_TN'])}, FP={format_int(agg['total_FP'])}, "
        f"FN={format_int(agg['total_FN'])}, TP={format_int(agg['total_TP'])}"
    )
    random_rows = []
    for _, row in random_compare.iterrows():
        random_rows.append(
            {
                "Evaluation": row["evaluation"],
                "Rows": format_int(row["rows"]),
                "Accuracy": format_metric(row["accuracy"]),
                "Precision": format_metric(row["precision_attack"]),
                "Recall": format_metric(row["recall_attack"]),
                "F1": format_metric(row["f1_attack"]),
                "FPR": format_metric(row["false_positive_rate"]),
                "MCC": format_metric(row["matthews_corrcoef"]),
            }
        )

    lines = [
        "# Đánh giá HGB theo SourceFile holdout",
        "",
        "## 1. Mục tiêu",
        "",
        "- Mỗi fold loại toàn bộ một SourceFile khỏi training.",
        "- Holdout không dùng để tuning, early stopping hoặc chọn threshold.",
        "- Threshold đánh giá cố định là 0.5.",
        "- Đây là đánh giá khó hơn random stratified validation vì nguồn holdout không xuất hiện trong training của fold đó.",
        "",
        "## 2. Thiết kế thí nghiệm",
        "",
        "- Có 8 fold, mỗi fold giữ lại một SourceFile làm holdout.",
        "- Mỗi fold lấy stratified train sample 500.000 dòng từ các SourceFile còn lại.",
        "- Cấu hình HGB giữ nguyên so với baseline.",
        "- Early stopping chỉ dùng 10% nội bộ của train sample.",
        "- SourceFile, Label và BinaryLabel không được dùng làm feature.",
        "- Validation và test chính thức không được sử dụng trong thí nghiệm source-holdout.",
        "",
        "## 3. Kết quả từng fold",
        "",
        *markdown_table(pd.DataFrame(fold_rows), list(fold_rows[0].keys())),
        "",
        "Với fold Monday, các metric liên quan đến lớp ATTACK được ghi N/A vì holdout chỉ có BENIGN.",
        "",
        "## 4. Khả năng phát hiện từng loại tấn công chưa từng thấy",
        "",
        *markdown_table(pd.DataFrame(unseen_rows), list(unseen_rows[0].keys())),
        "",
        "Các nhãn có rất ít dòng như Heartbleed hoặc Web Attack - Sql Injection cần được đọc cùng sample size, không nên diễn giải quá chắc.",
        "",
        "## 5. Kết quả tổng hợp",
        "",
        f"- Tổng confusion matrix: {total_cm}.",
        f"- Micro Precision={format_metric(agg['micro_precision_attack'])}, Recall={format_metric(agg['micro_recall_attack'])}, F1={format_metric(agg['micro_f1_attack'])}, FPR={format_metric(agg['micro_false_positive_rate'])}, MCC={format_metric(agg['micro_matthews_corrcoef'])}.",
        f"- Macro Recall trên 7 mixed folds={format_metric(agg['macro_recall_attack_mixed_folds'])}, Macro F1={format_metric(agg['macro_f1_attack_mixed_folds'])}.",
        f"- Tổng attack phát hiện đúng={format_int(agg['total_TP'])}, bỏ sót={format_int(agg['total_FN'])}.",
        f"- Tổng false positive={format_int(agg['total_FP'])}.",
        "",
        "## 6. So sánh với random stratified validation",
        "",
        *markdown_table(pd.DataFrame(random_rows), list(random_rows[0].keys())),
        "",
        "- Random validation đạt cao không có nghĩa model phát hiện tốt tấn công chưa từng thấy.",
        "- Random validation giữ cùng phân bố nguồn giữa train và validation.",
        "- Source-holdout loại toàn bộ SourceFile khỏi training.",
        "- Đây không phải hai lần đánh giá hoàn toàn đồng nhất; chênh lệch phản ánh độ khó khác nhau, không chỉ bản thân model.",
        "- Không gọi đây là zero-day detection hoàn chỉnh. Có thể xem là mô phỏng phát hiện attack label chưa xuất hiện trong training của từng fold.",
        "",
        "## 7. Hạn chế",
        "",
        "- SourceFile-level holdout chưa hoàn toàn là day-level holdout.",
        "- Một số ngày có nhiều SourceFile.",
        "- Mỗi fold huấn luyện một model khác nhau.",
        "- Một số attack label có rất ít mẫu.",
        "- Chỉ sử dụng CICIDS2017.",
        "- Threshold cố định 0.5 chưa chắc tối ưu cho nguồn mới.",
        "- Không tuning threshold bằng holdout để tránh leakage.",
        "- Chưa đánh giá test split chính thức.",
        "- Chưa đánh giá dữ liệu mạng thực tế hoặc dataset ngoài.",
        "",
        "## 8. Kết luận",
        "",
        "HGB rất mạnh trên random validation, nhưng hiệu quả giảm rõ ở một số source-holdout. Mức tổng quát hóa phụ thuộc mạnh vào loại tấn công. Kết quả source-holdout hữu ích để chỉ ra giới hạn của model trong bối cảnh khác nguồn, nhưng chưa chứng minh khả năng triển khai thực tế.",
        "",
    ]
    MARKDOWN_PATH.write_text("\n".join(lines), encoding="utf-8")


def validate_outputs(
    fold_summary: pd.DataFrame,
    aggregate: pd.DataFrame,
    per_label_summary: pd.DataFrame,
    unseen: pd.DataFrame,
    random_compare: pd.DataFrame,
) -> None:
    """Doc lai output va kiem tra sau khi ghi."""
    for path in [
        FOLD_SUMMARY_PATH,
        AGGREGATE_PATH,
        PER_LABEL_SUMMARY_PATH,
        UNSEEN_SUMMARY_PATH,
        RANDOM_COMPARISON_PATH,
        MARKDOWN_PATH,
        FIG_RECALL_FPR,
        FIG_UNSEEN_BY_LABEL,
        FIG_RANDOM_VS_SOURCE,
        FIG_ERROR_COUNTS,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Output chua duoc tao: {path}")
        if path.stat().st_size <= 0:
            raise ValueError(f"Output rong: {path}")

    fold_check = pd.read_csv(FOLD_SUMMARY_PATH)
    aggregate_check = pd.read_csv(AGGREGATE_PATH)
    per_label_check = pd.read_csv(PER_LABEL_SUMMARY_PATH)
    unseen_check = pd.read_csv(UNSEEN_SUMMARY_PATH)
    random_check = pd.read_csv(RANDOM_COMPARISON_PATH)
    if len(fold_check) != EXPECTED_FOLD_COUNT:
        raise ValueError("Fold summary doc lai khong du 8 fold.")
    if int(fold_check["holdout_rows"].sum()) != 1_761_542:
        raise ValueError("Tong holdout rows doc lai khong bang 1,761,542.")
    if int((fold_check[["TN", "FP", "FN", "TP"]].sum()).sum()) != 1_761_542:
        raise ValueError("Tong confusion doc lai khong bang train rows.")
    if int(per_label_check["rows"].sum()) != 1_761_542:
        raise ValueError("Tong per-label rows doc lai khong bang train rows.")
    monday = fold_check[fold_check["holdout_source"] == "Monday-WorkingHours.pcap_ISCX.csv"].iloc[0]
    for column in ["precision_attack", "recall_attack", "f1_attack", "matthews_corrcoef"]:
        if not pd.isna(monday[column]):
            raise ValueError("Metric NaN cua Monday da bi thay doi.")
    if len(aggregate_check) != 1 or len(random_check) != 2:
        raise ValueError("Aggregate/random comparison sai so dong.")
    if unseen_check.empty:
        raise ValueError("Unseen attack summary khong duoc rong.")
    markdown_text = MARKDOWN_PATH.read_text(encoding="utf-8").lower()
    banned_phrases = [
        "mô hình hoàn hảo",
        "phát hiện được mọi tấn công",
        "sẵn sàng triển khai thực tế",
        "chứng minh phát hiện zero-day",
    ]
    for phrase in banned_phrases:
        if phrase in markdown_text:
            raise ValueError(f"Markdown co ket luan phong dai: {phrase}")


def write_outputs(
    fold_summary: pd.DataFrame,
    aggregate: pd.DataFrame,
    per_label_summary: pd.DataFrame,
    unseen: pd.DataFrame,
    random_compare: pd.DataFrame,
) -> None:
    """Ghi CSV, Markdown va figures."""
    SOURCE_HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_summary.to_csv(FOLD_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    aggregate.to_csv(AGGREGATE_PATH, index=False, encoding="utf-8-sig")
    per_label_summary.to_csv(PER_LABEL_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    unseen.to_csv(UNSEEN_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    random_compare.to_csv(RANDOM_COMPARISON_PATH, index=False, encoding="utf-8-sig")
    write_figures(fold_summary, unseen, random_compare)
    write_markdown(fold_summary, unseen, aggregate, random_compare)


def print_summary(
    fold_summary: pd.DataFrame,
    aggregate: pd.DataFrame,
    unseen: pd.DataFrame,
    random_compare: pd.DataFrame,
) -> None:
    """In bang tom tat ra console."""
    print("\n8-fold source-holdout summary:")
    print(
        fold_summary[
            [
                "fold_index",
                "holdout_source",
                "holdout_rows",
                "precision_attack",
                "recall_attack",
                "f1_attack",
                "false_positive_rate",
                "TN",
                "FP",
                "FN",
                "TP",
            ]
        ].to_string(index=False)
    )
    agg = aggregate.iloc[0]
    print("\nAggregate confusion matrix:")
    print(
        pd.DataFrame(
            [
                {
                    "TN": agg["total_TN"],
                    "FP": agg["total_FP"],
                    "FN": agg["total_FN"],
                    "TP": agg["total_TP"],
                }
            ]
        ).to_string(index=False)
    )
    print("\nMicro metrics:")
    print(
        aggregate[
            [
                "micro_accuracy",
                "micro_precision_attack",
                "micro_recall_attack",
                "micro_f1_attack",
                "micro_false_positive_rate",
                "micro_matthews_corrcoef",
            ]
        ].to_string(index=False)
    )
    print("\nMacro metrics:")
    print(
        aggregate[
            [
                "macro_accuracy_all_folds",
                "macro_recall_attack_mixed_folds",
                "macro_f1_attack_mixed_folds",
                "macro_matthews_corrcoef_mixed_folds",
            ]
        ].to_string(index=False)
    )
    print("\nUnseen attack detection:")
    print(unseen[["Label", "rows", "detected_rows", "missed_rows", "detection_rate"]].to_string(index=False))
    print("\nRandom validation vs source-holdout:")
    print(random_compare.to_string(index=False))


def main() -> None:
    """Entry point."""
    fold_plan, coverage, source_summary, random_metrics = load_source_inputs()
    fold_metrics, per_label, _training_summary = load_all_folds(fold_plan)
    fold_summary = build_fold_summary(fold_metrics)
    per_label_summary = build_per_label_summary(per_label)
    validate_global_coverage(fold_summary, per_label_summary, source_summary)

    aggregate = build_aggregate_metrics(fold_summary)
    unseen = build_unseen_summary(per_label_summary)
    random_compare = build_random_comparison(random_metrics, aggregate)
    write_outputs(fold_summary, aggregate, per_label_summary, unseen, random_compare)
    validate_outputs(fold_summary, aggregate, per_label_summary, unseen, random_compare)
    print_summary(fold_summary, aggregate, unseen, random_compare)


if __name__ == "__main__":
    main()

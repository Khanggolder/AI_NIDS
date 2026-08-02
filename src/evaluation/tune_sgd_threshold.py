from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "sgd_logistic_baseline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "sgd_logistic_baseline_metadata.json"
VALIDATION_DIR = PROJECT_ROOT / "data" / "processed" / "CICIDS2017_splits" / "validation"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
FEATURE_COLUMNS_PATH = REPORT_DIR / "final_feature_columns.txt"
BASELINE_METRICS_PATH = REPORT_DIR / "baseline_validation_metrics.csv"

SWEEP_OUTPUT_PATH = REPORT_DIR / "sgd_threshold_sweep.csv"
RECOMMENDATIONS_OUTPUT_PATH = REPORT_DIR / "sgd_threshold_recommendations.csv"
PROBABILITY_SUMMARY_OUTPUT_PATH = REPORT_DIR / "sgd_probability_summary.csv"
PRECISION_RECALL_F1_FIGURE_PATH = (
    FIGURE_DIR / "sgd_threshold_precision_recall_f1.png"
)
FPR_RECALL_FIGURE_PATH = FIGURE_DIR / "sgd_threshold_fpr_recall.png"
LOW_RANGE_FIGURE_PATH = FIGURE_DIR / "sgd_threshold_low_range.png"

BINARY_LABEL_COLUMN = "BinaryLabel"
LABEL_COLUMN = "Label"
SOURCE_FILE_COLUMN = "SourceFile"
EXPECTED_FEATURE_COUNT = 69
BASELINE_THRESHOLD = 0.50
BASELINE_MATCH_TOLERANCE = 1e-10
LOW_RANGE_MAX_THRESHOLD = 0.10

RECOMMENDATION_COLUMNS = [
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


def build_threshold_grid() -> np.ndarray:
    """Build the full threshold grid, with dense coverage below 0.10."""
    low_log_thresholds = np.geomspace(1e-8, 1e-2, num=49)
    low_linear_thresholds = np.arange(0.01, 0.101, 0.001)
    normal_thresholds = np.arange(0.11, 0.951, 0.01)
    thresholds = np.concatenate(
        (
            np.array([0.0, 0.05, 0.50]),
            low_log_thresholds,
            low_linear_thresholds,
            normal_thresholds,
        )
    )
    thresholds = np.unique(np.round(thresholds, 12))
    thresholds.sort()
    return thresholds


THRESHOLDS = build_threshold_grid()


def threshold_exists(thresholds: np.ndarray, value: float) -> bool:
    """Return True when an exact grid value is present after rounding."""
    return bool(np.any(np.isclose(thresholds, value, rtol=0.0, atol=1e-12)))


def validate_threshold_grid(thresholds: np.ndarray) -> None:
    """Validate monotonicity, uniqueness, and required anchor thresholds."""
    if len(thresholds) == 0:
        raise ValueError("Threshold grid bi rong.")
    if not np.all(np.diff(thresholds) > 0):
        raise ValueError("Threshold grid phai tang dan va khong trung.")
    for required_threshold in [0.0, 0.05, 0.50]:
        if not threshold_exists(thresholds, required_threshold):
            raise ValueError(f"Threshold grid thieu {required_threshold}.")


def read_feature_columns() -> list[str]:
    """Read the exact ordered feature list used by the baseline model."""
    if not FEATURE_COLUMNS_PATH.exists():
        raise FileNotFoundError(f"Khong tim thay {FEATURE_COLUMNS_PATH}")

    feature_columns = [
        line.strip()
        for line in FEATURE_COLUMNS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(feature_columns) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Can dung {EXPECTED_FEATURE_COUNT} feature, "
            f"nhung doc duoc {len(feature_columns)} feature."
        )

    duplicate_features = [
        feature
        for feature, count in pd.Series(feature_columns).value_counts().items()
        if count > 1
    ]
    if duplicate_features:
        raise ValueError(f"Feature list co ten trung nhau: {duplicate_features}")

    forbidden = {LABEL_COLUMN, BINARY_LABEL_COLUMN, SOURCE_FILE_COLUMN}
    leaked_columns = forbidden.intersection(feature_columns)
    if leaked_columns:
        raise ValueError(f"Feature list chua cot cam: {sorted(leaked_columns)}")
    return feature_columns


def find_validation_parts() -> list[Path]:
    """Find validation Parquet parts without touching the test split."""
    validation_files = sorted(VALIDATION_DIR.glob("*.parquet"))
    if not validation_files:
        raise FileNotFoundError(f"Khong tim thay validation parquet trong {VALIDATION_DIR}")
    return validation_files


def model_input_columns(feature_columns: list[str]) -> list[str]:
    """Columns read from validation: only features and BinaryLabel."""
    return feature_columns + [BINARY_LABEL_COLUMN]


def load_pipeline() -> Pipeline:
    """Load the fitted SGD Logistic pipeline without modifying it."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Khong tim thay model: {MODEL_PATH}")
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Khong tim thay metadata: {METADATA_PATH}")

    pipeline = joblib.load(MODEL_PATH)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Model phai la sklearn Pipeline, hien la {type(pipeline)}")

    if "classifier" not in pipeline.named_steps:
        raise ValueError("Pipeline thieu step 'classifier'.")
    classifier = pipeline.named_steps["classifier"]
    classes = list(getattr(classifier, "classes_", []))
    if classes != [0, 1]:
        raise ValueError(f"Classifier classes_ phai la [0, 1], hien la {classes}.")
    return pipeline


def validate_validation_frame(
    df: pd.DataFrame,
    feature_columns: list[str],
    part_name: str,
) -> np.ndarray:
    """Validate one reduced validation part and return X float32."""
    expected_columns = model_input_columns(feature_columns)
    if list(df.columns) != expected_columns:
        raise ValueError(f"{part_name} co schema con sai.")

    forbidden_present = {LABEL_COLUMN, SOURCE_FILE_COLUMN}.intersection(df.columns)
    if forbidden_present:
        raise ValueError(f"Dang doc cot khong duoc dua vao model: {forbidden_present}")

    binary_values = set(df[BINARY_LABEL_COLUMN].unique().tolist())
    if not binary_values.issubset({0, 1}):
        raise ValueError(f"{part_name} co BinaryLabel ngoai 0/1: {sorted(binary_values)}")

    non_numeric = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(df[column])
    ]
    if non_numeric:
        raise TypeError(f"{part_name} co feature khong numeric: {non_numeric}")

    x = df[feature_columns].to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(x).all():
        raise ValueError(f"{part_name} con NaN hoac +/-inf trong feature.")
    return x


def get_attack_probability(pipeline: Pipeline, x: np.ndarray) -> np.ndarray:
    """Return predict_proba probability for ATTACK=1."""
    classifier = pipeline.named_steps["classifier"]
    classes = list(classifier.classes_)
    if classes != [0, 1]:
        raise ValueError(f"Classifier classes_ phai la [0, 1], hien la {classes}.")

    probabilities = pipeline.predict_proba(x)
    if probabilities.shape[1] != 2:
        raise ValueError(f"predict_proba phai tra 2 cot, hien la {probabilities.shape}.")

    attack_probability = probabilities[:, classes.index(1)]
    if not np.isfinite(attack_probability).all():
        raise ValueError("Xac suat ATTACK co NaN hoac +/-inf.")
    if np.any((attack_probability < 0.0) | (attack_probability > 1.0)):
        raise ValueError("Xac suat ATTACK nam ngoai [0, 1].")
    return attack_probability


def collect_validation_predictions(
    pipeline: Pipeline,
    validation_files: list[Path],
    feature_columns: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Predict validation probabilities by part and accumulate compact arrays."""
    y_true_parts: list[np.ndarray] = []
    probability_parts: list[np.ndarray] = []

    for part_index, validation_file in enumerate(validation_files, start=1):
        df = pd.read_parquet(
            validation_file,
            columns=model_input_columns(feature_columns),
            engine="pyarrow",
        )
        x = validate_validation_frame(df, feature_columns, validation_file.name)
        y = df[BINARY_LABEL_COLUMN].to_numpy(dtype=np.int8, copy=False)
        probability_attack = get_attack_probability(pipeline, x)

        y_true_parts.append(y.copy())
        probability_parts.append(probability_attack.copy())
        print(f"[validation] part {part_index}/{len(validation_files)}: {validation_file.name}")

    y_true = np.concatenate(y_true_parts)
    probability_attack = np.concatenate(probability_parts)
    observed_labels = set(np.unique(y_true).tolist())
    if observed_labels != {0, 1}:
        raise ValueError(f"Validation phai co ca nhan 0 va 1, hien co {observed_labels}.")
    return y_true, probability_attack


def compute_threshold_metrics(
    threshold: float,
    y_true: np.ndarray,
    probability_attack: np.ndarray,
) -> dict[str, float | int]:
    """Compute threshold-dependent metrics for ATTACK=1."""
    y_pred = (probability_attack >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    total = int(tn + fp + fn + tp)
    if total != len(y_true):
        raise ValueError(f"Confusion matrix tai threshold {threshold:.12g} sai tong.")

    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    false_positive_rate = fp / (fp + tn) if (fp + tn) else float("nan")
    false_negative_rate = fn / (fn + tp) if (fn + tp) else float("nan")

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_attack": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_attack": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "f1_attack": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": float(specificity),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
        "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "predicted_attack_rows": int(y_pred.sum()),
    }


def validate_metric_ranges(sweep_df: pd.DataFrame, validation_rows: int) -> None:
    """Validate metric domains and confusion matrix totals."""
    bounded_columns = [
        "accuracy",
        "precision_attack",
        "recall_attack",
        "f1_attack",
        "specificity",
        "false_positive_rate",
        "false_negative_rate",
    ]
    for column in bounded_columns:
        values = sweep_df[column].to_numpy(dtype=float)
        if np.any((values < 0.0) | (values > 1.0)):
            raise ValueError(f"Metric {column} nam ngoai [0, 1].")

    mcc_values = sweep_df["matthews_corrcoef"].to_numpy(dtype=float)
    if np.any((mcc_values < -1.0) | (mcc_values > 1.0)):
        raise ValueError("Matthews Correlation Coefficient nam ngoai [-1, 1].")

    confusion_totals = sweep_df[["TN", "FP", "FN", "TP"]].sum(axis=1)
    if not np.all(confusion_totals.to_numpy(dtype=int) == validation_rows):
        raise ValueError("Co threshold co confusion matrix khong bang validation rows.")


def validate_threshold_zero(sweep_df: pd.DataFrame) -> None:
    """Threshold 0.0 should classify every ATTACK row as ATTACK."""
    zero_rows = sweep_df[np.isclose(sweep_df["threshold"], 0.0, rtol=0.0, atol=1e-12)]
    if len(zero_rows) != 1:
        raise ValueError("Khong tim thay threshold 0.0 trong sweep.")
    recall_at_zero = float(zero_rows.iloc[0]["recall_attack"])
    if not np.isclose(recall_at_zero, 1.0, rtol=0.0, atol=1e-12):
        raise ValueError(f"Threshold 0.0 phai co Recall ATTACK = 1, hien la {recall_at_zero}.")


def sweep_thresholds(
    y_true: np.ndarray,
    probability_attack: np.ndarray,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    """Evaluate all thresholds in the supplied grid."""
    validate_threshold_grid(thresholds)
    rows = [
        compute_threshold_metrics(float(threshold), y_true, probability_attack)
        for threshold in thresholds
    ]
    sweep_df = pd.DataFrame(rows)
    validate_metric_ranges(sweep_df, len(y_true))
    validate_threshold_zero(sweep_df)
    return sweep_df


def probability_summary(
    y_true: np.ndarray,
    probability_attack: np.ndarray,
) -> pd.DataFrame:
    """Summarize predicted ATTACK probabilities by true BinaryLabel."""
    percentile_points = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    percentile_columns = [
        "percentile_01",
        "percentile_05",
        "percentile_10",
        "percentile_25",
        "median",
        "percentile_75",
        "percentile_90",
        "percentile_95",
        "percentile_99",
    ]
    rows: list[dict[str, float | int]] = []

    for binary_label in [0, 1]:
        probabilities = probability_attack[y_true == binary_label]
        if len(probabilities) == 0:
            raise ValueError(f"Validation khong co BinaryLabel={binary_label}.")
        percentiles = np.percentile(probabilities, percentile_points)
        row: dict[str, float | int] = {
            "BinaryLabel": binary_label,
            "rows": int(len(probabilities)),
            "minimum": float(np.min(probabilities)),
            "maximum": float(np.max(probabilities)),
            "equal_zero_rows": int(np.sum(probabilities == 0.0)),
            "below_1e_8_rows": int(np.sum(probabilities < 1e-8)),
            "below_1e_6_rows": int(np.sum(probabilities < 1e-6)),
            "below_1e_4_rows": int(np.sum(probabilities < 1e-4)),
            "below_1e_2_rows": int(np.sum(probabilities < 1e-2)),
            "below_5e_2_rows": int(np.sum(probabilities < 5e-2)),
        }
        for column, value in zip(percentile_columns, percentiles):
            row[column] = float(value)
        ordered_row = {
            "BinaryLabel": row["BinaryLabel"],
            "rows": row["rows"],
            "minimum": row["minimum"],
            "percentile_01": row["percentile_01"],
            "percentile_05": row["percentile_05"],
            "percentile_10": row["percentile_10"],
            "percentile_25": row["percentile_25"],
            "median": row["median"],
            "percentile_75": row["percentile_75"],
            "percentile_90": row["percentile_90"],
            "percentile_95": row["percentile_95"],
            "percentile_99": row["percentile_99"],
            "maximum": row["maximum"],
            "equal_zero_rows": row["equal_zero_rows"],
            "below_1e_8_rows": row["below_1e_8_rows"],
            "below_1e_6_rows": row["below_1e_6_rows"],
            "below_1e_4_rows": row["below_1e_4_rows"],
            "below_1e_2_rows": row["below_1e_2_rows"],
            "below_5e_2_rows": row["below_5e_2_rows"],
        }
        rows.append(ordered_row)

    return pd.DataFrame(rows)


def recommendation_row(strategy: str, row: pd.Series | None) -> dict[str, Any]:
    """Build one recommendation row; NaN metrics mean no threshold matched."""
    if row is None:
        result: dict[str, Any] = {column: np.nan for column in RECOMMENDATION_COLUMNS}
        result["strategy"] = strategy
        return result

    result = {"strategy": strategy}
    for column in RECOMMENDATION_COLUMNS:
        if column == "strategy":
            continue
        result[column] = row[column]
    return result


def choose_recommendations(sweep_df: pd.DataFrame) -> pd.DataFrame:
    """Create best_f1, recall_90, and balanced_security recommendations."""
    best_f1 = sweep_df.sort_values(
        ["f1_attack", "recall_attack", "threshold"],
        ascending=[False, False, False],
    ).iloc[0]

    recall_90_candidates = sweep_df[sweep_df["recall_attack"] >= 0.90]
    recall_90 = (
        recall_90_candidates.sort_values("threshold", ascending=False).iloc[0]
        if not recall_90_candidates.empty
        else None
    )

    balanced_candidates = sweep_df[sweep_df["recall_attack"] >= 0.85]
    balanced_security = (
        balanced_candidates.sort_values(
            ["false_positive_rate", "f1_attack", "threshold"],
            ascending=[True, False, False],
        ).iloc[0]
        if not balanced_candidates.empty
        else None
    )

    recommendations = pd.DataFrame(
        [
            recommendation_row("best_f1", best_f1),
            recommendation_row("recall_90", recall_90),
            recommendation_row("balanced_security", balanced_security),
        ],
        columns=RECOMMENDATION_COLUMNS,
    )
    return recommendations


def best_f1_boundary_warning(
    recommendations_df: pd.DataFrame,
    thresholds: np.ndarray,
) -> str | None:
    """Warn when best_f1 lands on the smallest positive or largest threshold."""
    best_f1_threshold = float(
        recommendations_df.loc[
            recommendations_df["strategy"] == "best_f1",
            "threshold",
        ].iloc[0]
    )
    positive_thresholds = thresholds[thresholds > 0]
    smallest_positive = float(positive_thresholds[0])
    largest_threshold = float(thresholds[-1])
    if np.isclose(best_f1_threshold, smallest_positive, rtol=0.0, atol=1e-12):
        return (
            "CANH BAO: best_f1 nam tai threshold duong nho nhat; "
            "optimum co the van nam ngoai grid phia thap."
        )
    if np.isclose(best_f1_threshold, largest_threshold, rtol=0.0, atol=1e-12):
        return (
            "CANH BAO: best_f1 nam tai threshold lon nhat; "
            "optimum co the van nam ngoai grid phia cao."
        )
    return None


def validate_baseline_threshold(sweep_df: pd.DataFrame) -> None:
    """Ensure threshold 0.50 matches the existing baseline validation metrics."""
    if not BASELINE_METRICS_PATH.exists():
        raise FileNotFoundError(f"Khong tim thay {BASELINE_METRICS_PATH}")

    baseline_df = pd.read_csv(BASELINE_METRICS_PATH)
    baseline_rows = baseline_df[baseline_df["model"] == "sgd_logistic"]
    if len(baseline_rows) != 1:
        raise ValueError("baseline_validation_metrics.csv phai co mot dong sgd_logistic.")

    threshold_rows = sweep_df[np.isclose(sweep_df["threshold"], BASELINE_THRESHOLD)]
    if len(threshold_rows) != 1:
        raise ValueError("Khong tim thay threshold 0.50 trong sweep.")

    baseline_row = baseline_rows.iloc[0]
    threshold_row = threshold_rows.iloc[0]
    compare_columns = [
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
    for column in compare_columns:
        baseline_value = float(baseline_row[column])
        threshold_value = float(threshold_row[column])
        if not np.isclose(
            baseline_value,
            threshold_value,
            rtol=0.0,
            atol=BASELINE_MATCH_TOLERANCE,
        ):
            raise ValueError(
                f"Metric {column} tai threshold 0.50 khong khop baseline: "
                f"{threshold_value} vs {baseline_value}."
            )


def recommendation_threshold(
    recommendations_df: pd.DataFrame,
    strategy: str,
) -> float | None:
    """Return a finite recommendation threshold when available."""
    values = recommendations_df.loc[recommendations_df["strategy"] == strategy, "threshold"]
    if values.empty:
        return None
    value = float(values.iloc[0])
    return value if np.isfinite(value) else None


def plot_precision_recall_f1(
    sweep_df: pd.DataFrame,
    best_f1_threshold: float,
) -> None:
    """Plot precision, recall, and F1 over the full threshold grid."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(sweep_df["threshold"], sweep_df["precision_attack"], label="Precision ATTACK")
    plt.plot(sweep_df["threshold"], sweep_df["recall_attack"], label="Recall ATTACK")
    plt.plot(sweep_df["threshold"], sweep_df["f1_attack"], label="F1 ATTACK")
    plt.axvline(BASELINE_THRESHOLD, color="black", linestyle="--", label="threshold 0.50")
    plt.axvline(best_f1_threshold, color="red", linestyle=":", label="best_f1")
    plt.xlabel("Threshold")
    plt.ylabel("Metric")
    plt.title("SGD Logistic Threshold Sweep: Precision, Recall, F1")
    plt.ylim(0.0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PRECISION_RECALL_F1_FIGURE_PATH, dpi=150)
    plt.close()


def plot_fpr_recall(sweep_df: pd.DataFrame) -> None:
    """Plot false positive rate and recall over the full threshold grid."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(sweep_df["threshold"], sweep_df["false_positive_rate"], label="False Positive Rate")
    plt.plot(sweep_df["threshold"], sweep_df["recall_attack"], label="Recall ATTACK")
    plt.axvline(BASELINE_THRESHOLD, color="black", linestyle="--", label="threshold 0.50")
    plt.xlabel("Threshold")
    plt.ylabel("Rate")
    plt.title("SGD Logistic Threshold Sweep: FPR vs Recall")
    plt.ylim(0.0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FPR_RECALL_FIGURE_PATH, dpi=150)
    plt.close()


def plot_low_range(
    sweep_df: pd.DataFrame,
    recommendations_df: pd.DataFrame,
) -> None:
    """Plot precision, recall, F1, and FPR for thresholds from 0 to 0.10."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    low_df = sweep_df[sweep_df["threshold"] <= LOW_RANGE_MAX_THRESHOLD]
    plt.figure(figsize=(10, 6))
    plt.plot(low_df["threshold"], low_df["precision_attack"], label="Precision ATTACK")
    plt.plot(low_df["threshold"], low_df["recall_attack"], label="Recall ATTACK")
    plt.plot(low_df["threshold"], low_df["f1_attack"], label="F1 ATTACK")
    plt.plot(low_df["threshold"], low_df["false_positive_rate"], label="False Positive Rate")
    plt.axvline(0.05, color="black", linestyle="--", label="threshold 0.05")

    markers = [
        ("best_f1", "red", ":"),
        ("recall_90", "purple", "-."),
        ("balanced_security", "green", "-"),
    ]
    for strategy, color, linestyle in markers:
        threshold = recommendation_threshold(recommendations_df, strategy)
        if threshold is not None and 0.0 <= threshold <= LOW_RANGE_MAX_THRESHOLD:
            plt.axvline(threshold, color=color, linestyle=linestyle, label=strategy)

    plt.xlabel("Threshold")
    plt.ylabel("Metric / Rate")
    plt.title("SGD Logistic Threshold Sweep: Low Threshold Range")
    plt.xlim(0.0, LOW_RANGE_MAX_THRESHOLD)
    plt.ylim(0.0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(LOW_RANGE_FIGURE_PATH, dpi=150)
    plt.close()


def save_reports(
    sweep_df: pd.DataFrame,
    recommendations_df: pd.DataFrame,
    probability_summary_df: pd.DataFrame,
) -> None:
    """Write sweep, recommendation, and probability summary CSV reports."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    sweep_df.to_csv(SWEEP_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    recommendations_df.to_csv(
        RECOMMENDATIONS_OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )
    probability_summary_df.to_csv(
        PROBABILITY_SUMMARY_OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    """Tune validation-only decision thresholds for the fitted SGD Logistic model."""
    validate_threshold_grid(THRESHOLDS)
    feature_columns = read_feature_columns()
    validation_files = find_validation_parts()
    pipeline = load_pipeline()

    y_true, probability_attack = collect_validation_predictions(
        pipeline,
        validation_files,
        feature_columns,
    )
    sweep_df = sweep_thresholds(y_true, probability_attack, THRESHOLDS)
    validate_baseline_threshold(sweep_df)

    recommendations_df = choose_recommendations(sweep_df)
    probability_summary_df = probability_summary(y_true, probability_attack)
    best_f1_threshold = float(
        recommendations_df.loc[
            recommendations_df["strategy"] == "best_f1",
            "threshold",
        ].iloc[0]
    )
    warning = best_f1_boundary_warning(recommendations_df, THRESHOLDS)

    save_reports(sweep_df, recommendations_df, probability_summary_df)
    plot_precision_recall_f1(sweep_df, best_f1_threshold)
    plot_fpr_recall(sweep_df)
    plot_low_range(sweep_df, recommendations_df)

    print("\nTHRESHOLD RECOMMENDATIONS")
    print(recommendations_df.to_string(index=False))
    print("\nPROBABILITY SUMMARY")
    print(probability_summary_df.to_string(index=False))
    if warning:
        print(f"\n{warning}")
    print(f"\nSo threshold da khao sat: {len(THRESHOLDS):,}")
    print(f"Da luu sweep: {SWEEP_OUTPUT_PATH}")
    print(f"Da luu recommendations: {RECOMMENDATIONS_OUTPUT_PATH}")
    print(f"Da luu probability summary: {PROBABILITY_SUMMARY_OUTPUT_PATH}")
    print(f"Da luu hinh: {PRECISION_RECALL_F1_FIGURE_PATH}")
    print(f"Da luu hinh: {FPR_RECALL_FIGURE_PATH}")
    print(f"Da luu hinh: {LOW_RANGE_FIGURE_PATH}")


if __name__ == "__main__":
    main()

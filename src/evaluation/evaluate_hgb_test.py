"""Đánh giá cuối cùng HGB baseline trên test split đã khóa.

Script này chỉ load model đã huấn luyện sẵn và đánh giá một lần trên test split.
Không có retrain, không tuning threshold và không ghi dự đoán/xác suất thô.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
SPLIT_ROOT = PROJECT_ROOT / "data" / "processed" / "CICIDS2017_splits"
TEST_DIR = SPLIT_ROOT / "test"
FINAL_TEST_DIR = REPORTS_DIR / "final_test"

MODEL_PATH = MODELS_DIR / "hist_gradient_boosting_baseline.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "hist_gradient_boosting_baseline_metadata.json"
FEATURE_COLUMNS_PATH = REPORTS_DIR / "final_feature_columns.txt"
VALIDATION_METRICS_PATH = REPORTS_DIR / "hgb_validation_metrics.csv"
SPLIT_SUMMARY_PATH = REPORTS_DIR / "split_summary.csv"
SPLIT_LABEL_DISTRIBUTION_PATH = REPORTS_DIR / "split_label_distribution.csv"
SPLIT_SOURCE_DISTRIBUTION_PATH = REPORTS_DIR / "split_source_distribution.csv"
SOURCE_HOLDOUT_SUMMARY_PATH = REPORTS_DIR / "source_holdout" / "source_holdout_summary.md"

TEST_METRICS_PATH = FINAL_TEST_DIR / "hgb_test_metrics.csv"
TEST_CONFUSION_MATRIX_PATH = FINAL_TEST_DIR / "hgb_test_confusion_matrix.csv"
TEST_PER_LABEL_PATH = FINAL_TEST_DIR / "hgb_test_per_label_metrics.csv"
TEST_METADATA_PATH = FINAL_TEST_DIR / "hgb_test_metadata.json"
VALIDATION_VS_TEST_PATH = FINAL_TEST_DIR / "hgb_validation_vs_test.csv"
TEST_SUMMARY_PATH = FINAL_TEST_DIR / "hgb_test_summary.md"
OFFICIAL_OUTPUT_PATHS = [
    TEST_METRICS_PATH,
    TEST_CONFUSION_MATRIX_PATH,
    TEST_PER_LABEL_PATH,
    TEST_METADATA_PATH,
    VALIDATION_VS_TEST_PATH,
    TEST_SUMMARY_PATH,
]

LABEL_COLUMN = "Label"
BINARY_LABEL_COLUMN = "BinaryLabel"
SOURCE_FILE_COLUMN = "SourceFile"
EXPECTED_FEATURE_COUNT = 69
EXPECTED_TEST_ROWS = 377_474
EXPECTED_TEST_BENIGN_ROWS = 313_746
EXPECTED_TEST_ATTACK_ROWS = 63_728
EXPECTED_TEST_SOURCE_FILES = 8
THRESHOLD = 0.5
RANDOM_STATE = 42
MODEL_DISPLAY_NAME = "HistGradientBoostingClassifier"
EVALUATION_NAME = "final_locked_test"
VALIDATION_EVALUATION_NAME = "random_stratified_validation"

EXPECTED_HGB_PARAMS: dict[str, Any] = {
    "loss": "log_loss",
    "learning_rate": 0.1,
    "max_iter": 200,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 50,
    "l2_regularization": 1.0,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 15,
    "random_state": RANDOM_STATE,
}

METRIC_COLUMNS = [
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
]


class EvaluationState:
    """Trạng thái tối thiểu để in chẩn đoán nếu có lỗi khi đọc test."""

    def __init__(self) -> None:
        self.last_part: str = "none"
        self.rows_read: int = 0
        self.temp_files: list[Path] = []


def utc_now() -> str:
    """Trả timestamp UTC dạng ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    """Tính SHA-256 bằng cách đọc trực tiếp file artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_feature_columns() -> list[str]:
    """Đọc feature contract đã khóa."""
    if not FEATURE_COLUMNS_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {FEATURE_COLUMNS_PATH}")
    features = [
        line.strip()
        for line in FEATURE_COLUMNS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(features) != EXPECTED_FEATURE_COUNT:
        raise ValueError(f"Cần đúng 69 feature, đọc được {len(features)}.")
    duplicate_features = [name for name, count in Counter(features).items() if count > 1]
    if duplicate_features:
        raise ValueError(f"Feature bị trùng tên: {duplicate_features}")
    forbidden = {LABEL_COLUMN, BINARY_LABEL_COLUMN, SOURCE_FILE_COLUMN}
    leaked = sorted(forbidden.intersection(features))
    if leaked:
        raise ValueError(f"Feature contract chứa cột metadata/target: {leaked}")
    return features


def load_json(path: Path) -> dict[str, Any]:
    """Đọc JSON UTF-8."""
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_locked_model() -> tuple[Pipeline, HistGradientBoostingClassifier, float]:
    """Load model artifact đã khóa và kiểm tra kiểu object."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy model: {MODEL_PATH}")

    start = time.perf_counter()
    pipeline = joblib.load(MODEL_PATH)
    model_load_seconds = time.perf_counter() - start

    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Model phải là sklearn.pipeline.Pipeline, hiện là {type(pipeline)}")
    if list(pipeline.named_steps) != ["classifier"]:
        raise ValueError(f"Pipeline phải chỉ có step classifier, hiện là {list(pipeline.named_steps)}")
    classifier = pipeline.named_steps["classifier"]
    if not isinstance(classifier, HistGradientBoostingClassifier):
        raise TypeError(f"classifier phải là HistGradientBoostingClassifier, hiện là {type(classifier)}")
    if not np.array_equal(getattr(classifier, "classes_", None), np.array([0, 1])):
        raise ValueError(f"classes_ phải đúng [0, 1], hiện là {getattr(classifier, 'classes_', None)}")
    if not hasattr(pipeline, "predict_proba"):
        raise ValueError("Pipeline không có predict_proba.")
    return pipeline, classifier, model_load_seconds


def validate_model_contract(
    metadata: dict[str, Any],
    classifier: HistGradientBoostingClassifier,
    feature_columns: list[str],
) -> None:
    """Đảm bảo artifact khớp cấu hình đã khóa trước khi mở test."""
    metadata_features = metadata.get("feature_columns")
    if not isinstance(metadata_features, list) or len(metadata_features) != EXPECTED_FEATURE_COUNT:
        raise ValueError("Metadata không có đúng 69 feature.")
    if metadata_features != feature_columns:
        raise ValueError("Feature order trong metadata không khớp final_feature_columns.txt.")
    if not math.isclose(float(metadata.get("threshold")), THRESHOLD, abs_tol=1e-12):
        raise ValueError("Threshold trong metadata không bằng 0.5.")

    params = classifier.get_params()
    for name, expected in EXPECTED_HGB_PARAMS.items():
        observed = params.get(name)
        if observed != expected:
            raise ValueError(f"HGB param {name} sai: {observed!r} != {expected!r}")


def read_validation_metrics() -> pd.DataFrame:
    """Đọc và kiểm tra report validation baseline đã khóa."""
    if not VALIDATION_METRICS_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {VALIDATION_METRICS_PATH}")
    validation = pd.read_csv(VALIDATION_METRICS_PATH)
    if len(validation) != 1:
        raise ValueError("hgb_validation_metrics.csv phải có đúng một dòng.")
    row = validation.iloc[0]
    expected_counts = {
        "validation_rows": 377_473,
        "TN": 313_597,
        "FP": 149,
        "FN": 87,
        "TP": 63_640,
    }
    for column, expected in expected_counts.items():
        if int(row[column]) != expected:
            raise ValueError(f"Validation report {column}={row[column]} khác {expected}.")
    return validation


def read_expected_test_summary() -> tuple[int, int, int]:
    """Đọc split_summary.csv và xác nhận số dòng test mong đợi."""
    if not SPLIT_SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {SPLIT_SUMMARY_PATH}")
    summary = pd.read_csv(SPLIT_SUMMARY_PATH)
    rows = summary.loc[summary["split"].astype(str) == "test"]
    if len(rows) != 1:
        raise ValueError("split_summary.csv phải có đúng một dòng test.")
    row = rows.iloc[0]
    observed = (int(row["rows"]), int(row["benign_rows"]), int(row["attack_rows"]))
    expected = (EXPECTED_TEST_ROWS, EXPECTED_TEST_BENIGN_ROWS, EXPECTED_TEST_ATTACK_ROWS)
    if observed != expected:
        raise ValueError(f"Test summary {observed} khác expected {expected}.")
    return observed


def expected_label_distribution() -> dict[tuple[str, int], int]:
    """Lấy manifest phân bố Label của test từ report split."""
    if not SPLIT_LABEL_DISTRIBUTION_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {SPLIT_LABEL_DISTRIBUTION_PATH}")
    distribution = pd.read_csv(SPLIT_LABEL_DISTRIBUTION_PATH)
    test_rows = distribution[distribution["split"].astype(str) == "test"].copy()
    required = {"Label", "BinaryLabel", "rows"}
    missing = required - set(test_rows.columns)
    if missing:
        raise ValueError(f"split_label_distribution.csv thiếu cột: {sorted(missing)}")
    if test_rows.empty:
        raise ValueError("Không có dòng split=test trong split_label_distribution.csv.")

    result: dict[tuple[str, int], int] = {}
    for row in test_rows.itertuples(index=False):
        key = (str(getattr(row, "Label")), int(getattr(row, "BinaryLabel")))
        if key in result:
            raise ValueError(f"Trùng khóa Label/BinaryLabel trong manifest test: {key}")
        result[key] = int(getattr(row, "rows"))
    if sum(result.values()) != EXPECTED_TEST_ROWS:
        raise ValueError("Tổng rows Label manifest test không bằng 377474.")
    return result


def expected_source_distribution() -> dict[str, int]:
    """Lấy manifest phân bố SourceFile của test từ report split."""
    if not SPLIT_SOURCE_DISTRIBUTION_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {SPLIT_SOURCE_DISTRIBUTION_PATH}")
    distribution = pd.read_csv(SPLIT_SOURCE_DISTRIBUTION_PATH)
    test_rows = distribution[distribution["split"].astype(str) == "test"].copy()
    required = {"SourceFile", "rows"}
    missing = required - set(test_rows.columns)
    if missing:
        raise ValueError(f"split_source_distribution.csv thiếu cột: {sorted(missing)}")
    if len(test_rows) != EXPECTED_TEST_SOURCE_FILES:
        raise ValueError(f"Test phải có đúng 8 SourceFile, hiện là {len(test_rows)}.")

    result: dict[str, int] = {}
    for row in test_rows.itertuples(index=False):
        source = str(getattr(row, "SourceFile"))
        if source in result:
            raise ValueError(f"Trùng SourceFile trong manifest test: {source}")
        result[source] = int(getattr(row, "rows"))
    if sum(result.values()) != EXPECTED_TEST_ROWS:
        raise ValueError("Tổng rows SourceFile manifest test không bằng 377474.")
    return result


def find_test_parts() -> list[Path]:
    """Liệt kê part test sau khi artifact đã được xác minh."""
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy test split: {TEST_DIR}")
    parts = sorted(TEST_DIR.glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"Không có Parquet part trong {TEST_DIR}")
    return parts


def fail_if_outputs_exist() -> None:
    """Không ghi đè bất kỳ output chính thức nào."""
    existing = [path for path in OFFICIAL_OUTPUT_PATHS if path.exists()]
    if existing:
        formatted = "\n".join(str(path) for path in existing)
        raise FileExistsError(f"Output chính thức đã tồn tại, dừng trước khi đọc test:\n{formatted}")


def validate_test_part_frame(
    df: pd.DataFrame,
    feature_columns: list[str],
    part_name: str,
) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    """Kiểm tra một part test và trả về X/y/Label/SourceFile."""
    expected_columns = feature_columns + [LABEL_COLUMN, BINARY_LABEL_COLUMN, SOURCE_FILE_COLUMN]
    if list(df.columns) != expected_columns:
        raise ValueError(f"{part_name} không đúng schema feature + Label/BinaryLabel/SourceFile.")
    if len(set(df.columns)) != len(df.columns):
        raise ValueError(f"{part_name} có tên cột trùng.")
    if len(df) == 0:
        raise ValueError(f"{part_name} không có dòng nào.")

    if df[LABEL_COLUMN].isna().any():
        raise ValueError(f"{part_name} có Label NaN.")
    if df[SOURCE_FILE_COLUMN].isna().any():
        raise ValueError(f"{part_name} có SourceFile NaN.")
    labels = df[LABEL_COLUMN].astype(str)
    source_files = df[SOURCE_FILE_COLUMN].astype(str)
    if labels.str.strip().eq("").any():
        raise ValueError(f"{part_name} có Label rỗng.")
    if source_files.str.strip().eq("").any():
        raise ValueError(f"{part_name} có SourceFile rỗng.")

    if df[BINARY_LABEL_COLUMN].isna().any():
        raise ValueError(f"{part_name} có BinaryLabel NaN.")
    y = df[BINARY_LABEL_COLUMN].to_numpy(dtype=np.int8, copy=False)
    if not set(np.unique(y).tolist()).issubset({0, 1}):
        raise ValueError(f"{part_name} có BinaryLabel ngoài 0/1.")

    non_numeric = [
        column for column in feature_columns if not pd.api.types.is_numeric_dtype(df[column])
    ]
    if non_numeric:
        raise TypeError(f"{part_name} có feature không numeric: {non_numeric}")
    if df[feature_columns].isna().any().any():
        raise ValueError(f"{part_name} có NaN trong feature.")
    x = df[feature_columns].to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(x).all():
        raise ValueError(f"{part_name} có +/-inf trong feature.")
    return x, y, labels, source_files


def get_attack_probability(pipeline: Pipeline, classifier: HistGradientBoostingClassifier, x: np.ndarray) -> np.ndarray:
    """Tính xác suất ATTACK theo vị trí class 1 từ classes_."""
    classes = list(classifier.classes_)
    class_one_index = classes.index(1)
    probabilities = pipeline.predict_proba(x)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError(f"predict_proba trả shape không hợp lệ: {probabilities.shape}")
    probability_attack = probabilities[:, class_one_index]
    if not np.isfinite(probability_attack).all():
        raise ValueError("Xác suất ATTACK có NaN hoặc +/-inf.")
    if np.any((probability_attack < 0.0) | (probability_attack > 1.0)):
        raise ValueError("Xác suất ATTACK ngoài [0, 1].")
    return probability_attack


def update_per_label_counts(
    per_label_counts: Counter[tuple[str, int, int]],
    labels: pd.Series,
    binary_labels: np.ndarray,
    predictions: np.ndarray,
) -> None:
    """Cộng dồn số dự đoán theo từng Label/BinaryLabel."""
    frame = pd.DataFrame(
        {
            "Label": labels.to_numpy(copy=False),
            "BinaryLabel": binary_labels,
            "prediction": predictions,
        }
    )
    grouped = frame.groupby(["Label", "BinaryLabel", "prediction"], dropna=False).size()
    for (label, binary_label, prediction), count in grouped.items():
        per_label_counts[(str(label), int(binary_label), int(prediction))] += int(count)


def evaluate_test_split(
    pipeline: Pipeline,
    classifier: HistGradientBoostingClassifier,
    feature_columns: list[str],
    expected_labels: dict[tuple[str, int], int],
    expected_sources: dict[str, int],
    state: EvaluationState,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Counter[tuple[str, int]], Counter[str], Counter[tuple[str, int, int]], int, float]:
    """Đọc mỗi part test đúng một lần, predict và cộng dồn manifest."""
    parts = find_test_parts()
    y_true = np.empty(EXPECTED_TEST_ROWS, dtype=np.int8)
    probability_attack = np.empty(EXPECTED_TEST_ROWS, dtype=np.float32)
    predictions = np.empty(EXPECTED_TEST_ROWS, dtype=np.int8)
    label_counts: Counter[tuple[str, int]] = Counter()
    source_counts: Counter[str] = Counter()
    per_label_counts: Counter[tuple[str, int, int]] = Counter()

    start = time.perf_counter()
    offset = 0
    read_columns = feature_columns + [LABEL_COLUMN, BINARY_LABEL_COLUMN, SOURCE_FILE_COLUMN]
    for part_index, part_path in enumerate(parts, start=1):
        state.last_part = part_path.name
        df = pd.read_parquet(part_path, columns=read_columns, engine="pyarrow")
        if offset + len(df) > EXPECTED_TEST_ROWS:
            raise ValueError("Số dòng test đọc được vượt quá 377474.")
        x, y_part, labels, source_files = validate_test_part_frame(df, feature_columns, part_path.name)
        prob_part = get_attack_probability(pipeline, classifier, x)
        pred_part = (prob_part >= THRESHOLD).astype(np.int8)

        next_offset = offset + len(df)
        y_true[offset:next_offset] = y_part
        probability_attack[offset:next_offset] = prob_part.astype(np.float32, copy=False)
        predictions[offset:next_offset] = pred_part
        offset = next_offset
        state.rows_read = offset

        for (label, binary_label), count in df.groupby([LABEL_COLUMN, BINARY_LABEL_COLUMN]).size().items():
            label_counts[(str(label), int(binary_label))] += int(count)
        for source_file, count in source_files.value_counts().items():
            source_counts[str(source_file)] += int(count)
        update_per_label_counts(per_label_counts, labels, y_part, pred_part)
        print(f"[test] part {part_index}/{len(parts)}: {part_path.name}, rows={len(df):,}")

    elapsed = time.perf_counter() - start
    if offset != EXPECTED_TEST_ROWS:
        raise ValueError(f"Số dòng test đọc được {offset:,}, không phải 377474.")
    validate_manifest_counts(label_counts, expected_labels, "Label/BinaryLabel")
    validate_manifest_counts(source_counts, expected_sources, "SourceFile")
    return y_true, probability_attack, predictions, label_counts, source_counts, per_label_counts, len(parts), elapsed


def validate_manifest_counts(
    observed: Counter[Any],
    expected: dict[Any, int],
    name: str,
) -> None:
    """Đối chiếu manifest expected/observed theo khóa chính xác."""
    observed_dict = dict(observed)
    missing = sorted(set(expected) - set(observed_dict))
    extra = sorted(set(observed_dict) - set(expected))
    if missing:
        raise ValueError(f"Thiếu khóa {name}: {missing}")
    if extra:
        raise ValueError(f"Dư khóa {name}: {extra}")
    mismatched = [
        (key, observed_dict[key], expected[key])
        for key in expected
        if int(observed_dict[key]) != int(expected[key])
    ]
    if mismatched:
        raise ValueError(f"Số dòng {name} không khớp: {mismatched[:10]}")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probability_attack: np.ndarray,
    parquet_part_count: int,
    model_load_seconds: float,
    test_read_and_inference_seconds: float,
    metrics_seconds: float,
    total_evaluation_seconds: float,
) -> dict[str, Any]:
    """Tính metric test tại threshold 0.5."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    if int(tn + fp) != EXPECTED_TEST_BENIGN_ROWS:
        raise ValueError("TN + FP không bằng số BENIGN test.")
    if int(fn + tp) != EXPECTED_TEST_ATTACK_ROWS:
        raise ValueError("FN + TP không bằng số ATTACK test.")
    if int(tn + fp + fn + tp) != EXPECTED_TEST_ROWS:
        raise ValueError("Confusion matrix không bằng tổng test.")
    if (tp + fp) == 0 or (tp + fn) == 0 or (tn + fp) == 0:
        raise ValueError("Mẫu test hoặc prediction không đủ để tính metric hữu hạn.")

    metric_row: dict[str, Any] = {
        "model": MODEL_DISPLAY_NAME,
        "evaluation": EVALUATION_NAME,
        "threshold": THRESHOLD,
        "test_rows": EXPECTED_TEST_ROWS,
        "test_benign_rows": EXPECTED_TEST_BENIGN_ROWS,
        "test_attack_rows": EXPECTED_TEST_ATTACK_ROWS,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_attack": float(precision_score(y_true, y_pred, pos_label=1)),
        "recall_attack": float(recall_score(y_true, y_pred, pos_label=1)),
        "f1_attack": float(f1_score(y_true, y_pred, pos_label=1)),
        "specificity": float(tn / (tn + fp)),
        "false_positive_rate": float(fp / (fp + tn)),
        "false_negative_rate": float(fn / (fn + tp)),
        "roc_auc": float(roc_auc_score(y_true, probability_attack)),
        "average_precision": float(average_precision_score(y_true, probability_attack)),
        "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "parquet_part_count": parquet_part_count,
        "model_load_seconds": model_load_seconds,
        "test_read_and_inference_seconds": test_read_and_inference_seconds,
        "metrics_seconds": metrics_seconds,
        "total_evaluation_seconds": total_evaluation_seconds,
        "flows_per_second": EXPECTED_TEST_ROWS / test_read_and_inference_seconds,
    }
    validate_metric_row(metric_row)
    return metric_row


def validate_metric_row(row: dict[str, Any]) -> None:
    """Kiểm tra miền giá trị metric."""
    for column in METRIC_COLUMNS:
        value = float(row[column])
        if not np.isfinite(value):
            raise ValueError(f"Metric {column} không hữu hạn.")
    for column in METRIC_COLUMNS[:-1]:
        value = float(row[column])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Metric {column} ngoài [0, 1]: {value}")
    if not -1.0 <= float(row["matthews_corrcoef"]) <= 1.0:
        raise ValueError("MCC ngoài [-1, 1].")
    for column in [
        "model_load_seconds",
        "test_read_and_inference_seconds",
        "metrics_seconds",
        "total_evaluation_seconds",
        "flows_per_second",
    ]:
        value = float(row[column])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Timing/throughput {column} không hợp lệ: {value}")


def build_per_label_metrics(
    per_label_counts: Counter[tuple[str, int, int]],
    expected_labels: dict[tuple[str, int], int],
    metric_row: dict[str, Any],
) -> pd.DataFrame:
    """Tạo report phát hiện theo Label."""
    rows: list[dict[str, Any]] = []
    for (label, binary_label), total_rows in expected_labels.items():
        predicted_benign = per_label_counts[(label, binary_label, 0)]
        predicted_attack = per_label_counts[(label, binary_label, 1)]
        if predicted_benign + predicted_attack != total_rows:
            raise ValueError(f"Per-label counts không khớp rows của {(label, binary_label)}")
        if binary_label == 1:
            correct_rows = predicted_attack
            error_rows = predicted_benign
            attack_detection_rate = predicted_attack / total_rows
            benign_false_positive_rate = np.nan
        elif binary_label == 0:
            correct_rows = predicted_benign
            error_rows = predicted_attack
            attack_detection_rate = np.nan
            benign_false_positive_rate = predicted_attack / total_rows
        else:
            raise ValueError(f"BinaryLabel ngoài 0/1 trong per-label: {binary_label}")
        rows.append(
            {
                "Label": label,
                "BinaryLabel": binary_label,
                "rows": int(total_rows),
                "predicted_benign_rows": int(predicted_benign),
                "predicted_attack_rows": int(predicted_attack),
                "correct_rows": int(correct_rows),
                "error_rows": int(error_rows),
                "attack_detection_rate": attack_detection_rate,
                "benign_false_positive_rate": benign_false_positive_rate,
            }
        )

    per_label = pd.DataFrame(rows)
    per_label["_attack_sort_rows"] = np.where(per_label["BinaryLabel"] == 1, per_label["rows"], 0)
    per_label = per_label.sort_values(
        ["BinaryLabel", "_attack_sort_rows", "Label"],
        ascending=[True, False, True],
    ).drop(columns=["_attack_sort_rows"])
    validate_per_label_metrics(per_label, metric_row, expected_labels)
    return per_label


def validate_per_label_metrics(
    per_label: pd.DataFrame,
    metric_row: dict[str, Any],
    expected_labels: dict[tuple[str, int], int],
) -> None:
    """Kiểm tra report per-label khớp manifest và confusion matrix."""
    if len(per_label) != len(expected_labels):
        raise ValueError("Số dòng per-label không khớp manifest Label.")
    for row in per_label.itertuples(index=False):
        if int(row.predicted_benign_rows) + int(row.predicted_attack_rows) != int(row.rows):
            raise ValueError(f"Prediction per-label không khớp rows: {row.Label}")
        if int(row.correct_rows) + int(row.error_rows) != int(row.rows):
            raise ValueError(f"Correct/error per-label không khớp rows: {row.Label}")
        key = (str(row.Label), int(row.BinaryLabel))
        if int(row.rows) != expected_labels[key]:
            raise ValueError(f"Per-label rows không khớp manifest: {key}")

    if int(per_label["rows"].sum()) != EXPECTED_TEST_ROWS:
        raise ValueError("Tổng per-label rows không bằng 377474.")
    benign = per_label[per_label["BinaryLabel"] == 0]
    attacks = per_label[per_label["BinaryLabel"] == 1]
    if int(benign["predicted_benign_rows"].sum()) != int(metric_row["TN"]):
        raise ValueError("Per-label BENIGN predicted_benign không khớp TN.")
    if int(benign["predicted_attack_rows"].sum()) != int(metric_row["FP"]):
        raise ValueError("Per-label BENIGN predicted_attack không khớp FP.")
    if int(attacks["predicted_benign_rows"].sum()) != int(metric_row["FN"]):
        raise ValueError("Per-label ATTACK predicted_benign không khớp FN.")
    if int(attacks["predicted_attack_rows"].sum()) != int(metric_row["TP"]):
        raise ValueError("Per-label ATTACK predicted_attack không khớp TP.")


def build_confusion_matrix(metric_row: dict[str, Any]) -> pd.DataFrame:
    """Tạo CSV confusion matrix một dòng."""
    return pd.DataFrame(
        [
            {
                "model": metric_row["model"],
                "evaluation": metric_row["evaluation"],
                "threshold": metric_row["threshold"],
                "TN": metric_row["TN"],
                "FP": metric_row["FP"],
                "FN": metric_row["FN"],
                "TP": metric_row["TP"],
                "test_rows": metric_row["test_rows"],
            }
        ]
    )


def build_validation_vs_test(validation_metrics: pd.DataFrame, metric_row: dict[str, Any]) -> pd.DataFrame:
    """Tạo bảng so sánh validation và final test."""
    validation = validation_metrics.iloc[0]
    rows = [
        {
            "evaluation": VALIDATION_EVALUATION_NAME,
            "rows": int(validation["validation_rows"]),
            **{column: float(validation[column]) for column in METRIC_COLUMNS},
            "TN": int(validation["TN"]),
            "FP": int(validation["FP"]),
            "FN": int(validation["FN"]),
            "TP": int(validation["TP"]),
        },
        {
            "evaluation": EVALUATION_NAME,
            "rows": int(metric_row["test_rows"]),
            **{column: float(metric_row[column]) for column in METRIC_COLUMNS},
            "TN": int(metric_row["TN"]),
            "FP": int(metric_row["FP"]),
            "FN": int(metric_row["FN"]),
            "TP": int(metric_row["TP"]),
        },
    ]
    return pd.DataFrame(rows)


def build_metadata(
    metadata: dict[str, Any],
    classifier: HistGradientBoostingClassifier,
    feature_columns: list[str],
    metric_row: dict[str, Any],
    started_at: str,
    completed_at: str,
    model_sha256: str,
    model_metadata_sha256: str,
    feature_columns_sha256: str,
) -> dict[str, Any]:
    """Tạo metadata final test, không chứa prediction/probability array."""
    return {
        "evaluation_name": EVALUATION_NAME,
        "model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "model_metadata_path": str(MODEL_METADATA_PATH.relative_to(PROJECT_ROOT)),
        "feature_columns_path": str(FEATURE_COLUMNS_PATH.relative_to(PROJECT_ROOT)),
        "test_directory": str(TEST_DIR.relative_to(PROJECT_ROOT)),
        "model_class": type(classifier).__name__,
        "pipeline_steps": ["classifier"],
        "classes": [int(value) for value in classifier.classes_.tolist()],
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "threshold": THRESHOLD,
        "threshold_source": "predeclared_hgb_model_metadata",
        "threshold_locked_before_test": True,
        "test_used_for_training": False,
        "test_used_for_early_stopping": False,
        "test_used_for_threshold_selection": False,
        "test_used_for_model_selection": False,
        "validation_used_for_training": False,
        "model_retrained_after_test": False,
        "test_rows_expected": EXPECTED_TEST_ROWS,
        "test_rows_observed": int(metric_row["test_rows"]),
        "test_benign_rows": int(metric_row["test_benign_rows"]),
        "test_attack_rows": int(metric_row["test_attack_rows"]),
        "parquet_part_count": int(metric_row["parquet_part_count"]),
        "random_state": int(metadata.get("random_state", RANDOM_STATE)),
        "model_params": classifier.get_params(),
        "model_n_iter": int(getattr(classifier, "n_iter_", 0)),
        "model_file_sha256": model_sha256,
        "model_metadata_sha256": model_metadata_sha256,
        "feature_columns_file_sha256": feature_columns_sha256,
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
    }


def format_float(value: float) -> str:
    """Định dạng metric cho Markdown."""
    if isinstance(value, float) and np.isnan(value):
        return "N/A"
    return f"{float(value):.6f}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Tạo bảng Markdown đơn giản."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def build_markdown_summary(
    metric_row: dict[str, Any],
    per_label: pd.DataFrame,
    validation_vs_test: pd.DataFrame,
) -> str:
    """Viết báo cáo Markdown tiếng Việt, diễn giải thận trọng."""
    config_rows = [
        ["Model artifact", str(MODEL_PATH.relative_to(PROJECT_ROOT))],
        ["Train sample", "500.000 dòng stratified từ train split"],
        ["Feature", "69 feature theo final_feature_columns.txt"],
        ["Threshold", "0.5"],
        ["Internal early stopping", "10% nội bộ của train sample"],
        ["n_iter_", "184"],
        ["Scaler", "Không có"],
    ]
    hgb_params_text = ", ".join(f"{key}={value!r}" for key, value in EXPECTED_HGB_PARAMS.items())

    overall_rows = [
        ["Rows", f"{int(metric_row['test_rows']):,}"],
        ["Accuracy", format_float(metric_row["accuracy"])],
        ["Precision", format_float(metric_row["precision_attack"])],
        ["Recall", format_float(metric_row["recall_attack"])],
        ["F1", format_float(metric_row["f1_attack"])],
        ["Specificity", format_float(metric_row["specificity"])],
        ["FPR", format_float(metric_row["false_positive_rate"])],
        ["FNR", format_float(metric_row["false_negative_rate"])],
        ["ROC-AUC", format_float(metric_row["roc_auc"])],
        ["Average Precision", format_float(metric_row["average_precision"])],
        ["MCC", format_float(metric_row["matthews_corrcoef"])],
        ["TN", f"{int(metric_row['TN']):,}"],
        ["FP", f"{int(metric_row['FP']):,}"],
        ["FN", f"{int(metric_row['FN']):,}"],
        ["TP", f"{int(metric_row['TP']):,}"],
    ]

    per_label_rows: list[list[str]] = []
    for row in per_label.itertuples(index=False):
        if int(row.BinaryLabel) == 0:
            rate = f"BENIGN FPR={format_float(row.benign_false_positive_rate)}"
        else:
            rate = format_float(row.attack_detection_rate)
        per_label_rows.append(
            [
                str(row.Label),
                f"{int(row.rows):,}",
                f"{int(row.predicted_attack_rows):,}",
                f"{int(row.predicted_benign_rows):,}",
                rate,
            ]
        )

    comparison_rows: list[list[str]] = []
    for row in validation_vs_test.itertuples(index=False):
        comparison_rows.append(
            [
                str(row.evaluation),
                f"{int(row.rows):,}",
                format_float(row.accuracy),
                format_float(row.precision_attack),
                format_float(row.recall_attack),
                format_float(row.f1_attack),
                format_float(row.false_positive_rate),
                format_float(row.matthews_corrcoef),
            ]
        )

    return "\n\n".join(
        [
            "# Đánh giá cuối cùng HGB trên test split",
            "## 1. Mục tiêu\n\n"
            "- Test chỉ được mở sau khi model, feature order và threshold đã khóa.\n"
            "- Test không dùng cho training, tuning hoặc model selection.\n"
            "- Threshold đánh giá cố định là 0.5.",
            "## 2. Cấu hình đã khóa\n\n"
            + markdown_table(["Mục", "Giá trị"], config_rows)
            + f"\n\nCấu hình HGB đã khóa: `{hgb_params_text}`.",
            "## 3. Kết quả tổng thể\n\n" + markdown_table(["Metric", "Giá trị"], overall_rows),
            "## 4. Kết quả theo loại lưu lượng\n\n"
            + markdown_table(
                ["Label", "Rows", "Detected as ATTACK", "Predicted as BENIGN", "Detection rate"],
                per_label_rows,
            )
            + "\n\nCác label có rất ít mẫu cần được đọc thận trọng, không nên diễn giải quá mạnh.",
            "## 5. So sánh validation và test\n\n"
            + markdown_table(
                ["Evaluation", "Rows", "Accuracy", "Precision", "Recall", "F1", "FPR", "MCC"],
                comparison_rows,
            )
            + "\n\nValidation và test cùng dùng chiến lược random stratified split. "
            "Test chưa được sử dụng trước lần đánh giá này, và kết quả test không được dùng để sửa model hoặc threshold.",
            "## 6. Liên hệ với source-holdout\n\n"
            "Random test đánh giá khả năng phân loại trong cùng cơ chế chia ngẫu nhiên. "
            "Source-holdout là tình huống khó hơn vì loại toàn bộ một SourceFile khỏi training của từng fold. "
            "Vì vậy, kết quả test cao không phủ nhận các giới hạn đã thấy trong source-holdout. "
            "Không gọi kết quả này là zero-day detection hoàn chỉnh.",
            "## 7. Hạn chế\n\n"
            "- Chỉ sử dụng CICIDS2017.\n"
            "- Random stratified test vẫn chia sẻ phân bố nguồn với train.\n"
            "- Một số pattern hoặc duplicate gần giống có thể tồn tại giữa các split dù exact duplicate/conflict đã được loại trước split.\n"
            "- Threshold 0.5 được khóa trước test nhưng chưa chắc phù hợp mọi môi trường.\n"
            "- Chưa đánh giá dataset ngoài.\n"
            "- Chưa đánh giá traffic trực tiếp.\n"
            "- Test chỉ được dùng một lần và không được dùng để tuning sau đó.",
            "## 8. Kết luận\n\n"
            "Trên test split random stratified, HGB baseline đạt kết quả phân loại rất cao ở threshold 0.5. "
            "Kết quả này nên được đặt cạnh source-holdout, nơi hiệu quả giảm mạnh ở một số nguồn và loại tấn công. "
            "Vì vậy, báo cáo này chỉ phản ánh hiệu năng trên test split chính thức của CICIDS2017, "
            "không chứng minh mô hình sẵn sàng triển khai thực tế, không khẳng định phát hiện mọi tấn công, "
            "và không chứng minh zero-day detection.",
        ]
    ) + "\n"


def prepare_output_payloads(
    metric_row: dict[str, Any],
    per_label: pd.DataFrame,
    validation_vs_test: pd.DataFrame,
    metadata: dict[str, Any],
    markdown: str,
) -> dict[Path, Any]:
    """Chuẩn bị toàn bộ output trong bộ nhớ trước khi ghi."""
    metrics_df = pd.DataFrame([metric_row])
    confusion_df = build_confusion_matrix(metric_row)
    if int(confusion_df.iloc[0]["TN"]) != int(metric_row["TN"]):
        raise ValueError("Confusion matrix output không khớp metrics.")
    return {
        TEST_METRICS_PATH: metrics_df,
        TEST_CONFUSION_MATRIX_PATH: confusion_df,
        TEST_PER_LABEL_PATH: per_label,
        TEST_METADATA_PATH: metadata,
        VALIDATION_VS_TEST_PATH: validation_vs_test,
        TEST_SUMMARY_PATH: markdown,
    }


def write_outputs_atomically(payloads: dict[Path, Any], state: EvaluationState) -> None:
    """Ghi file tạm rồi replace sang tên chính thức."""
    FINAL_TEST_DIR.mkdir(parents=True, exist_ok=True)
    temp_paths: list[Path] = []
    try:
        for index, (target, payload) in enumerate(payloads.items(), start=1):
            temp = target.with_name(f".{target.name}.tmp-{index}")
            state.temp_files.append(temp)
            temp_paths.append(temp)
            if isinstance(payload, pd.DataFrame):
                payload.to_csv(temp, index=False, encoding="utf-8-sig")
            elif isinstance(payload, dict):
                temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            elif isinstance(payload, str):
                temp.write_text(payload, encoding="utf-8")
            else:
                raise TypeError(f"Payload không hỗ trợ cho {target}: {type(payload)}")

        for temp, target in zip(temp_paths, payloads):
            temp.replace(target)
            if temp in state.temp_files:
                state.temp_files.remove(temp)
    except Exception:
        cleanup_temp_files(state)
        raise


def cleanup_temp_files(state: EvaluationState) -> None:
    """Xóa file tạm do script vừa tạo."""
    for temp in list(state.temp_files):
        try:
            if temp.exists():
                temp.unlink()
        finally:
            state.temp_files.remove(temp)


def validate_written_outputs(
    metric_row: dict[str, Any],
    expected_labels: dict[tuple[str, int], int],
    model_sha_before: str,
    metadata_sha_before: str,
) -> None:
    """Đọc lại sáu output và xác nhận tính đồng bộ sau khi ghi."""
    missing = [path for path in OFFICIAL_OUTPUT_PATHS if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Thiếu output sau ghi: {missing}")

    metrics = pd.read_csv(TEST_METRICS_PATH)
    confusion = pd.read_csv(TEST_CONFUSION_MATRIX_PATH)
    per_label = pd.read_csv(TEST_PER_LABEL_PATH)
    metadata = load_json(TEST_METADATA_PATH)
    validation_vs_test = pd.read_csv(VALIDATION_VS_TEST_PATH)
    summary_text = TEST_SUMMARY_PATH.read_text(encoding="utf-8")

    if len(metrics) != 1:
        raise ValueError("hgb_test_metrics.csv phải có đúng một dòng.")
    if len(confusion) != 1:
        raise ValueError("hgb_test_confusion_matrix.csv phải có đúng một dòng.")
    for column in ["TN", "FP", "FN", "TP"]:
        if int(metrics.iloc[0][column]) != int(confusion.iloc[0][column]):
            raise ValueError(f"Confusion {column} không khớp metrics.")
    if int(per_label["rows"].sum()) != EXPECTED_TEST_ROWS:
        raise ValueError("Per-label tổng rows không bằng 377474.")
    validate_manifest_counts(
        Counter(
            {
                (str(row.Label), int(row.BinaryLabel)): int(row.rows)
                for row in per_label.itertuples(index=False)
            }
        ),
        expected_labels,
        "per-label output",
    )
    flags = {
        "threshold_locked_before_test": True,
        "test_used_for_training": False,
        "test_used_for_early_stopping": False,
        "test_used_for_threshold_selection": False,
        "test_used_for_model_selection": False,
        "validation_used_for_training": False,
        "model_retrained_after_test": False,
    }
    for flag, expected in flags.items():
        if metadata.get(flag) is not expected:
            raise ValueError(f"Metadata flag {flag} phải là {expected}.")
    if int(metadata["feature_count"]) != EXPECTED_FEATURE_COUNT:
        raise ValueError("Metadata feature_count không bằng 69.")
    if not math.isclose(float(metadata["threshold"]), THRESHOLD, abs_tol=1e-12):
        raise ValueError("Metadata threshold không bằng 0.5.")
    if len(validation_vs_test) != 2:
        raise ValueError("hgb_validation_vs_test.csv phải có hai dòng.")
    if "# Đánh giá cuối cùng HGB trên test split" not in summary_text:
        raise ValueError("Markdown summary thiếu tiêu đề chính.")
    if sha256_file(MODEL_PATH) != model_sha_before:
        raise ValueError("Model hash thay đổi sau đánh giá.")
    if sha256_file(MODEL_METADATA_PATH) != metadata_sha_before:
        raise ValueError("Model metadata hash thay đổi sau đánh giá.")
    if int(metrics.iloc[0]["test_rows"]) != int(metric_row["test_rows"]):
        raise ValueError("Metrics sau ghi không khớp metric trong bộ nhớ.")


def main() -> None:
    """Chạy đánh giá final test đúng một lần với model HGB đã khóa."""
    state = EvaluationState()
    started_at = utc_now()
    try:
        fail_if_outputs_exist()
        feature_columns = read_feature_columns()
        model_metadata = load_json(MODEL_METADATA_PATH)
        validation_metrics = read_validation_metrics()
        read_expected_test_summary()
        expected_labels = expected_label_distribution()
        expected_sources = expected_source_distribution()
        model_sha = sha256_file(MODEL_PATH)
        model_metadata_sha = sha256_file(MODEL_METADATA_PATH)
        feature_columns_sha = sha256_file(FEATURE_COLUMNS_PATH)

        pipeline, classifier, model_load_seconds = load_locked_model()
        validate_model_contract(model_metadata, classifier, feature_columns)

        total_start = time.perf_counter()
        (
            y_true,
            probability_attack,
            y_pred,
            _label_counts,
            _source_counts,
            per_label_counts,
            parquet_part_count,
            test_read_and_inference_seconds,
        ) = evaluate_test_split(
            pipeline,
            classifier,
            feature_columns,
            expected_labels,
            expected_sources,
            state,
        )
        if set(np.unique(y_true).tolist()) != {0, 1}:
            raise ValueError("Test phải có cả BinaryLabel 0 và 1.")

        metrics_start = time.perf_counter()
        preliminary_total = time.perf_counter() - total_start + model_load_seconds
        metrics_seconds_placeholder = 0.0
        metric_row = compute_metrics(
            y_true,
            y_pred,
            probability_attack,
            parquet_part_count,
            model_load_seconds,
            test_read_and_inference_seconds,
            metrics_seconds_placeholder,
            preliminary_total,
        )
        per_label = build_per_label_metrics(per_label_counts, expected_labels, metric_row)
        validation_vs_test = build_validation_vs_test(validation_metrics, metric_row)
        metrics_seconds = time.perf_counter() - metrics_start
        total_evaluation_seconds = time.perf_counter() - total_start + model_load_seconds
        metric_row = compute_metrics(
            y_true,
            y_pred,
            probability_attack,
            parquet_part_count,
            model_load_seconds,
            test_read_and_inference_seconds,
            metrics_seconds,
            total_evaluation_seconds,
        )
        per_label = build_per_label_metrics(per_label_counts, expected_labels, metric_row)
        validation_vs_test = build_validation_vs_test(validation_metrics, metric_row)

        completed_at = utc_now()
        output_metadata = build_metadata(
            model_metadata,
            classifier,
            feature_columns,
            metric_row,
            started_at,
            completed_at,
            model_sha,
            model_metadata_sha,
            feature_columns_sha,
        )
        markdown = build_markdown_summary(metric_row, per_label, validation_vs_test)
        payloads = prepare_output_payloads(
            metric_row,
            per_label,
            validation_vs_test,
            output_metadata,
            markdown,
        )
        write_outputs_atomically(payloads, state)
        validate_written_outputs(metric_row, expected_labels, model_sha, model_metadata_sha)

        print("\nFINAL HGB TEST METRICS")
        display_columns = [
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
        ]
        print(pd.DataFrame([metric_row])[display_columns].to_string(index=False))
        print(f"\nParquet parts: {parquet_part_count}")
        print(f"Test rows: {EXPECTED_TEST_ROWS:,}")
        print(f"BENIGN={EXPECTED_TEST_BENIGN_ROWS:,}, ATTACK={EXPECTED_TEST_ATTACK_ROWS:,}")
        print(f"Throughput: {metric_row['flows_per_second']:.2f} flows/s")
    except Exception:
        cleanup_temp_files(state)
        print("\nFINAL TEST FAILED", file=sys.stderr)
        print(f"last_test_part={state.last_part}", file=sys.stderr)
        print(f"rows_read={state.rows_read}", file=sys.stderr)
        print("temp_files=" + ", ".join(str(path) for path in state.temp_files), file=sys.stderr)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()


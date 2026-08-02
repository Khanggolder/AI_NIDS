from __future__ import annotations

import inspect
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "data" / "processed" / "CICIDS2017_splits"
TRAIN_DIR = SPLIT_ROOT / "train"
VALIDATION_DIR = SPLIT_ROOT / "validation"
REPORT_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"
FEATURE_COLUMNS_PATH = REPORT_DIR / "final_feature_columns.txt"
SPLIT_SUMMARY_PATH = REPORT_DIR / "split_summary.csv"

MODEL_PATH = MODEL_DIR / "hist_gradient_boosting_baseline.joblib"
METADATA_PATH = MODEL_DIR / "hist_gradient_boosting_baseline_metadata.json"
METRICS_PATH = REPORT_DIR / "hgb_validation_metrics.csv"
CONFUSION_MATRIX_PATH = REPORT_DIR / "hgb_confusion_matrix.csv"
SAMPLE_SUMMARY_PATH = REPORT_DIR / "hgb_training_sample_summary.csv"

LABEL_COLUMN = "Label"
BINARY_LABEL_COLUMN = "BinaryLabel"
SOURCE_FILE_COLUMN = "SourceFile"
EXPECTED_FEATURE_COUNT = 69
TRAIN_SAMPLE_SIZE = 500_000
RANDOM_STATE = 42
THRESHOLD = 0.5
MODEL_NAME = "hist_gradient_boosting"

HGB_PARAMS: dict[str, Any] = {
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
    "verbose": 1,
}

METRIC_DISPLAY_COLUMNS = [
    "model",
    "accuracy",
    "precision_attack",
    "recall_attack",
    "f1_attack",
    "specificity",
    "false_positive_rate",
    "roc_auc",
    "average_precision",
    "matthews_corrcoef",
]


def read_feature_columns() -> list[str]:
    """Read the exact ordered feature columns created by the data pipeline."""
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
            f"nhung doc duoc {len(feature_columns)}."
        )

    duplicate_features = [
        column for column, count in Counter(feature_columns).items() if count > 1
    ]
    if duplicate_features:
        raise ValueError(f"Feature bi trung ten: {duplicate_features}")

    forbidden = {LABEL_COLUMN, BINARY_LABEL_COLUMN, SOURCE_FILE_COLUMN}
    leaked_columns = forbidden.intersection(feature_columns)
    if leaked_columns:
        raise ValueError(f"Feature list chua cot khong duoc dung: {sorted(leaked_columns)}")
    return feature_columns


def read_split_summary() -> pd.DataFrame:
    """Read split_summary.csv and validate the required columns."""
    if not SPLIT_SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Khong tim thay {SPLIT_SUMMARY_PATH}")

    summary = pd.read_csv(SPLIT_SUMMARY_PATH)
    required_columns = {
        "split",
        "rows",
        "percentage",
        "benign_rows",
        "attack_rows",
        "benign_percentage",
        "attack_percentage",
    }
    missing_columns = required_columns - set(summary.columns)
    if missing_columns:
        raise ValueError(f"split_summary.csv thieu cot: {sorted(missing_columns)}")
    return summary


def split_summary_rows(summary: pd.DataFrame, split_name: str) -> int:
    """Return one split row count from split_summary.csv."""
    rows = summary.loc[summary["split"].astype(str) == split_name, "rows"]
    if len(rows) != 1:
        raise ValueError(f"split_summary.csv phai co dung mot dong cho {split_name}.")
    return int(rows.iloc[0])


def find_parquet_parts(directory: Path, split_name: str) -> list[Path]:
    """Find Parquet files for train or validation only."""
    parquet_files = sorted(directory.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"Khong tim thay parquet cho {split_name}: {directory}")
    return parquet_files


def full_schema_columns(feature_columns: list[str]) -> list[str]:
    """Full split schema, including metadata columns."""
    return feature_columns + [LABEL_COLUMN, BINARY_LABEL_COLUMN, SOURCE_FILE_COLUMN]


def model_input_columns(feature_columns: list[str]) -> list[str]:
    """Columns read into model code: features plus target only."""
    return feature_columns + [BINARY_LABEL_COLUMN]


def inspect_parquet_schema(
    parquet_files: list[Path],
    feature_columns: list[str],
    split_name: str,
) -> tuple[pa.Schema, int, list[int]]:
    """Check full schema from Parquet metadata and return row counts."""
    expected_columns = full_schema_columns(feature_columns)
    first_schema = pq.ParquetFile(parquet_files[0]).schema_arrow
    if first_schema.names != expected_columns:
        raise ValueError(f"Schema {split_name} khong khop feature list.")

    row_counts: list[int] = []
    total_rows = 0
    for parquet_file in parquet_files:
        parquet = pq.ParquetFile(parquet_file)
        if not parquet.schema_arrow.equals(first_schema, check_metadata=False):
            raise ValueError(f"{parquet_file.name} co schema khac part dau tien.")
        rows = parquet.metadata.num_rows
        row_counts.append(rows)
        total_rows += rows

    if total_rows == 0:
        raise ValueError(f"{split_name} khong co dong nao.")
    return first_schema, total_rows, row_counts


def validate_split_summary_rows(
    summary: pd.DataFrame,
    train_rows_metadata: int,
    validation_rows_metadata: int,
) -> None:
    """Compare split_summary.csv with train and validation metadata."""
    train_rows_summary = split_summary_rows(summary, "train")
    validation_rows_summary = split_summary_rows(summary, "validation")
    if train_rows_summary != train_rows_metadata:
        raise ValueError(
            "So dong train trong split_summary.csv "
            f"({train_rows_summary:,}) khac metadata Parquet ({train_rows_metadata:,})."
        )
    if validation_rows_summary != validation_rows_metadata:
        raise ValueError(
            "So dong validation trong split_summary.csv "
            f"({validation_rows_summary:,}) khac metadata Parquet "
            f"({validation_rows_metadata:,})."
        )


def validate_hgb_signature() -> None:
    """Ensure the installed sklearn version supports the requested parameters."""
    signature = inspect.signature(HistGradientBoostingClassifier)
    supported_params = set(signature.parameters)
    missing_params = sorted(set(HGB_PARAMS) - supported_params)
    if missing_params:
        raise ValueError(
            "HistGradientBoostingClassifier cua sklearn hien tai khong ho tro: "
            f"{missing_params}. Signature: {signature}"
        )


def load_binary_labels(
    train_files: list[Path],
    total_train_rows: int,
) -> np.ndarray:
    """Pass 1: read only BinaryLabel from train parts."""
    labels = np.empty(total_train_rows, dtype=np.int8)
    offset = 0
    for part_index, parquet_file in enumerate(train_files, start=1):
        series = pd.read_parquet(
            parquet_file,
            columns=[BINARY_LABEL_COLUMN],
            engine="pyarrow",
        )[BINARY_LABEL_COLUMN]
        if series.isna().any():
            raise ValueError(f"{parquet_file.name} co BinaryLabel bi NaN.")
        values = series.to_numpy(dtype=np.int8, copy=False)
        unique_values = set(np.unique(values).tolist())
        if not unique_values.issubset({0, 1}):
            raise ValueError(
                f"{parquet_file.name} co BinaryLabel ngoai 0/1: {sorted(unique_values)}"
            )
        labels[offset : offset + len(values)] = values
        offset += len(values)
        print(f"[sample labels] part {part_index}/{len(train_files)}: {parquet_file.name}")

    if offset != total_train_rows:
        raise ValueError("So BinaryLabel doc duoc khong khop metadata train.")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("Train can co ca BinaryLabel 0 va 1.")
    return labels


def select_train_sample_indices(train_labels: np.ndarray) -> np.ndarray:
    """Select exactly TRAIN_SAMPLE_SIZE train global row indices with stratification."""
    if len(train_labels) < TRAIN_SAMPLE_SIZE:
        raise ValueError(
            f"Train chi co {len(train_labels):,} dong, nho hon sample size "
            f"{TRAIN_SAMPLE_SIZE:,}."
        )

    all_indices = np.arange(len(train_labels), dtype=np.int64)
    sample_indices, _ = train_test_split(
        all_indices,
        train_size=TRAIN_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
        stratify=train_labels,
    )
    if len(sample_indices) != TRAIN_SAMPLE_SIZE:
        raise ValueError("Sample index khong dung 500.000 dong.")
    return np.sort(sample_indices)


def validate_model_input_frame(
    df: pd.DataFrame,
    feature_columns: list[str],
    part_name: str,
) -> np.ndarray:
    """Validate reduced model input columns and return X as float32."""
    expected_columns = model_input_columns(feature_columns)
    if list(df.columns) != expected_columns:
        raise ValueError(f"{part_name} co schema con sai.")

    forbidden_present = {LABEL_COLUMN, SOURCE_FILE_COLUMN}.intersection(df.columns)
    if forbidden_present:
        raise ValueError(f"Model input doc cot cam: {sorted(forbidden_present)}")

    non_numeric = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(df[column])
    ]
    if non_numeric:
        raise TypeError(f"{part_name} co feature khong numeric: {non_numeric}")

    binary_values = set(df[BINARY_LABEL_COLUMN].unique().tolist())
    if not binary_values.issubset({0, 1}):
        raise ValueError(f"{part_name} co BinaryLabel ngoai 0/1: {sorted(binary_values)}")

    x = df[feature_columns].to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(x).all():
        raise ValueError(f"{part_name} con NaN hoac +/-inf trong feature.")
    return x


def fill_train_sample_arrays(
    train_files: list[Path],
    row_counts: list[int],
    feature_columns: list[str],
    sample_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pass 2: fill preallocated sample arrays using global row offsets."""
    x_sample = np.empty((TRAIN_SAMPLE_SIZE, len(feature_columns)), dtype=np.float32)
    y_sample = np.empty(TRAIN_SAMPLE_SIZE, dtype=np.int8)
    filled_rows = 0
    global_offset = 0

    for part_index, (parquet_file, part_rows) in enumerate(
        zip(train_files, row_counts),
        start=1,
    ):
        part_start = global_offset
        part_end = global_offset + part_rows
        left = np.searchsorted(sample_indices, part_start, side="left")
        right = np.searchsorted(sample_indices, part_end, side="left")

        if right > left:
            selected_global = sample_indices[left:right]
            local_rows = selected_global - part_start
            df = pd.read_parquet(
                parquet_file,
                columns=model_input_columns(feature_columns),
                engine="pyarrow",
            )
            x_part = validate_model_input_frame(df, feature_columns, parquet_file.name)
            y_part = df[BINARY_LABEL_COLUMN].to_numpy(dtype=np.int8, copy=False)

            take_count = len(local_rows)
            x_sample[filled_rows : filled_rows + take_count] = x_part[local_rows]
            y_sample[filled_rows : filled_rows + take_count] = y_part[local_rows]
            filled_rows += take_count
            print(
                f"[sample fill] part {part_index}/{len(train_files)}: "
                f"{parquet_file.name}, selected={take_count:,}"
            )
        else:
            print(
                f"[sample fill] part {part_index}/{len(train_files)}: "
                f"{parquet_file.name}, selected=0"
            )

        global_offset = part_end

    if filled_rows != TRAIN_SAMPLE_SIZE:
        raise ValueError(f"Da fill {filled_rows:,} dong, khong phai {TRAIN_SAMPLE_SIZE:,}.")
    return x_sample, y_sample


def validate_train_sample(
    x_sample: np.ndarray,
    y_sample: np.ndarray,
    train_labels: np.ndarray,
) -> None:
    """Run required checks for the sampled train matrix."""
    if x_sample.shape != (TRAIN_SAMPLE_SIZE, EXPECTED_FEATURE_COUNT):
        raise ValueError(f"X_train_sample co shape sai: {x_sample.shape}")
    if y_sample.shape != (TRAIN_SAMPLE_SIZE,):
        raise ValueError(f"y_train_sample co shape sai: {y_sample.shape}")
    if set(np.unique(y_sample).tolist()) != {0, 1}:
        raise ValueError("Train sample can co ca BinaryLabel 0 va 1.")
    if not np.isfinite(x_sample).all():
        raise ValueError("Train sample con NaN hoac +/-inf.")

    full_attack_rate = float(np.mean(train_labels == 1))
    sample_attack_rate = float(np.mean(y_sample == 1))
    if abs(sample_attack_rate - full_attack_rate) > 0.001:
        raise ValueError(
            "Ty le ATTACK sample lech qua 0,1 diem phan tram: "
            f"sample={sample_attack_rate:.6f}, full={full_attack_rate:.6f}."
        )


def create_training_sample(
    train_files: list[Path],
    train_row_counts: list[int],
    feature_columns: list[str],
    total_train_rows: int,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Create a deterministic stratified train sample from train parts only."""
    start_time = time.perf_counter()
    train_labels = load_binary_labels(train_files, total_train_rows)
    sample_indices = select_train_sample_indices(train_labels)
    x_sample, y_sample = fill_train_sample_arrays(
        train_files,
        train_row_counts,
        feature_columns,
        sample_indices,
    )
    validate_train_sample(x_sample, y_sample, train_labels)
    sampling_seconds = time.perf_counter() - start_time
    return x_sample, y_sample, sampling_seconds, train_labels


def make_classifier_pipeline() -> Pipeline:
    """Create the HistGradientBoosting pipeline without a scaler."""
    validate_hgb_signature()
    classifier = HistGradientBoostingClassifier(**HGB_PARAMS)
    return Pipeline([("classifier", classifier)])


def fit_model(
    pipeline: Pipeline,
    x_sample: np.ndarray,
    y_sample: np.ndarray,
) -> float:
    """Fit the HGB model on the sampled train data."""
    start_time = time.perf_counter()
    pipeline.fit(x_sample, y_sample)
    return time.perf_counter() - start_time


def get_attack_probability(pipeline: Pipeline, x: np.ndarray) -> np.ndarray:
    """Return predict_proba probability for ATTACK=1."""
    classifier = pipeline.named_steps["classifier"]
    classes = list(getattr(classifier, "classes_", []))
    if classes != [0, 1]:
        raise ValueError(f"classes_ phai la [0, 1], hien la {classes}.")

    probabilities = pipeline.predict_proba(x)
    if probabilities.shape[1] != 2:
        raise ValueError(f"predict_proba phai tra 2 cot, hien la {probabilities.shape}.")

    attack_probability = probabilities[:, classes.index(1)]
    if not np.isfinite(attack_probability).all():
        raise ValueError("Xac suat ATTACK co NaN hoac +/-inf.")
    if np.any((attack_probability < 0.0) | (attack_probability > 1.0)):
        raise ValueError("Xac suat ATTACK ngoai [0, 1].")
    return attack_probability


def evaluate_validation(
    pipeline: Pipeline,
    validation_files: list[Path],
    feature_columns: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int]:
    """Evaluate the whole validation split by part."""
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []
    probability_parts: list[np.ndarray] = []
    validation_rows = 0
    model_inference_seconds = 0.0
    total_start_time = time.perf_counter()

    for part_index, parquet_file in enumerate(validation_files, start=1):
        df = pd.read_parquet(
            parquet_file,
            columns=model_input_columns(feature_columns),
            engine="pyarrow",
        )
        x = validate_model_input_frame(df, feature_columns, parquet_file.name)
        y = df[BINARY_LABEL_COLUMN].to_numpy(dtype=np.int8, copy=False)
        if set(np.unique(y).tolist()) - {0, 1}:
            raise ValueError(f"{parquet_file.name} co BinaryLabel ngoai 0/1.")

        predict_start = time.perf_counter()
        probability_attack = get_attack_probability(pipeline, x)
        model_inference_seconds += time.perf_counter() - predict_start

        y_pred = (probability_attack >= THRESHOLD).astype(np.int8)
        y_true_parts.append(y.copy())
        y_pred_parts.append(y_pred)
        probability_parts.append(probability_attack.astype(np.float32, copy=False))
        validation_rows += len(y)
        print(f"[validation] part {part_index}/{len(validation_files)}: {parquet_file.name}")

    validation_total_seconds = time.perf_counter() - total_start_time
    y_true = np.concatenate(y_true_parts)
    y_pred = np.concatenate(y_pred_parts)
    probability_attack = np.concatenate(probability_parts)
    if set(np.unique(y_true).tolist()) != {0, 1}:
        raise ValueError("Validation can co ca BinaryLabel 0 va 1.")
    return (
        y_true,
        y_pred,
        probability_attack,
        model_inference_seconds,
        validation_total_seconds,
        validation_rows,
    )


def safe_metric(metric_name: str, metric_func: Any, *args: Any, **kwargs: Any) -> float:
    """Compute a metric and return NaN for undefined metric cases."""
    try:
        return float(metric_func(*args, **kwargs))
    except ValueError as error:
        print(f"[metric] {metric_name} khong tinh duoc: {error}")
        return float("nan")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probability_attack: np.ndarray,
    sampling_seconds: float,
    training_seconds: float,
    model_inference_seconds: float,
    validation_total_seconds: float,
    validation_rows: int,
) -> dict[str, float | int | str]:
    """Compute validation metrics for the HGB model."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    false_positive_rate = fp / (fp + tn) if (fp + tn) else float("nan")
    false_negative_rate = fn / (fn + tp) if (fn + tp) else float("nan")
    flows_per_second = (
        validation_rows / model_inference_seconds
        if model_inference_seconds > 0
        else float("nan")
    )

    return {
        "model": MODEL_NAME,
        "accuracy": safe_metric("accuracy", accuracy_score, y_true, y_pred),
        "precision_attack": safe_metric(
            "precision_attack",
            precision_score,
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0,
        ),
        "recall_attack": safe_metric(
            "recall_attack",
            recall_score,
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0,
        ),
        "f1_attack": safe_metric(
            "f1_attack",
            f1_score,
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0,
        ),
        "specificity": float(specificity),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
        "roc_auc": safe_metric("roc_auc", roc_auc_score, y_true, probability_attack),
        "average_precision": safe_metric(
            "average_precision",
            average_precision_score,
            y_true,
            probability_attack,
        ),
        "matthews_corrcoef": safe_metric(
            "matthews_corrcoef",
            matthews_corrcoef,
            y_true,
            y_pred,
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "sampling_seconds": sampling_seconds,
        "training_seconds": training_seconds,
        "model_inference_seconds": model_inference_seconds,
        "validation_total_seconds": validation_total_seconds,
        "flows_per_second": flows_per_second,
        "n_iter": 0,
        "train_sample_rows": TRAIN_SAMPLE_SIZE,
        "validation_rows": validation_rows,
    }


def validate_metric_ranges(metric_row: dict[str, float | int | str]) -> None:
    """Validate metric domains and confusion matrix total."""
    bounded_metric_names = [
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
    for metric_name in bounded_metric_names:
        value = metric_row[metric_name]
        if isinstance(value, float) and np.isnan(value):
            continue
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"Metric {metric_name} ngoai [0, 1]: {value}")

    mcc = metric_row["matthews_corrcoef"]
    if not (isinstance(mcc, float) and np.isnan(mcc)) and not -1.0 <= float(mcc) <= 1.0:
        raise ValueError(f"MCC ngoai [-1, 1]: {mcc}")

    confusion_total = (
        int(metric_row["TN"])
        + int(metric_row["FP"])
        + int(metric_row["FN"])
        + int(metric_row["TP"])
    )
    if confusion_total != int(metric_row["validation_rows"]):
        raise ValueError("Confusion matrix khong bang tong validation.")


def training_sample_summary(y_sample: np.ndarray) -> pd.DataFrame:
    """Build class distribution report for the sampled train data."""
    rows: list[dict[str, float | int]] = []
    total = len(y_sample)
    for binary_label in [0, 1]:
        count = int(np.sum(y_sample == binary_label))
        rows.append(
            {
                "BinaryLabel": binary_label,
                "rows": count,
                "percentage": count / total * 100,
            }
        )
    return pd.DataFrame(rows)


def save_reports(
    metric_row: dict[str, float | int | str],
    sample_summary_df: pd.DataFrame,
) -> None:
    """Write validation metrics, confusion matrix, and sample summary."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metric_row]).to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [
            {
                "model": metric_row["model"],
                "TN": metric_row["TN"],
                "FP": metric_row["FP"],
                "FN": metric_row["FN"],
                "TP": metric_row["TP"],
            }
        ]
    ).to_csv(CONFUSION_MATRIX_PATH, index=False, encoding="utf-8-sig")
    sample_summary_df.to_csv(SAMPLE_SUMMARY_PATH, index=False, encoding="utf-8-sig")


def save_model_and_metadata(
    pipeline: Pipeline,
    feature_columns: list[str],
    y_sample: np.ndarray,
    validation_rows: int,
) -> None:
    """Save the fitted HGB pipeline and metadata."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    classifier = pipeline.named_steps["classifier"]
    n_iter = int(getattr(classifier, "n_iter_", 0))
    metadata = {
        "model_name": MODEL_NAME,
        "feature_columns": feature_columns,
        "target_column": BINARY_LABEL_COLUMN,
        "threshold": THRESHOLD,
        "random_state": RANDOM_STATE,
        "requested_train_sample_size": TRAIN_SAMPLE_SIZE,
        "actual_train_sample_size": int(len(y_sample)),
        "train_sample_benign_rows": int(np.sum(y_sample == 0)),
        "train_sample_attack_rows": int(np.sum(y_sample == 1)),
        "validation_rows": int(validation_rows),
        "sklearn_version": sklearn.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_parameters": classifier.get_params(),
        "n_iter_": n_iter,
        "early_stopping": HGB_PARAMS["early_stopping"],
        "train_sample_selection_method": (
            "stratified global row index sample from train split only; "
            "train_test_split(train_size=500000, random_state=42, stratify=BinaryLabel)"
        ),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def validate_saved_pipeline(
    pipeline: Pipeline,
    validation_files: list[Path],
    feature_columns: list[str],
) -> None:
    """Reload the joblib file and compare probabilities on one validation batch."""
    x, _ = load_one_validation_part(validation_files[0], feature_columns)
    sample = x[: min(512, len(x))]
    if len(sample) == 0:
        raise ValueError("Validation sample de kiem tra model bi rong.")

    original_probability = get_attack_probability(pipeline, sample)
    loaded_pipeline = joblib.load(MODEL_PATH)
    loaded_probability = get_attack_probability(loaded_pipeline, sample)
    if not np.allclose(original_probability, loaded_probability):
        raise ValueError("Model sau khi load cho xac suat khac truoc khi luu.")


def load_one_validation_part(
    parquet_file: Path,
    feature_columns: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Load one validation part using model input columns only."""
    df = pd.read_parquet(
        parquet_file,
        columns=model_input_columns(feature_columns),
        engine="pyarrow",
    )
    x = validate_model_input_frame(df, feature_columns, parquet_file.name)
    y = df[BINARY_LABEL_COLUMN].to_numpy(dtype=np.int8, copy=False)
    return x, y


def print_final_summary(
    metric_row: dict[str, float | int | str],
    sample_summary_df: pd.DataFrame,
    sampling_seconds: float,
    training_seconds: float,
    n_iter: int,
) -> None:
    """Print a concise final summary after future training runs."""
    print("\nTRAIN SAMPLE CLASS DISTRIBUTION")
    print(sample_summary_df.to_string(index=False))
    print(f"\nn_iter_: {n_iter}")
    print(f"sampling_seconds: {sampling_seconds:.3f}")
    print(f"training_seconds: {training_seconds:.3f}")
    print(f"inference_throughput: {metric_row['flows_per_second']:.2f} flows/s")
    print("\nVALIDATION METRICS")
    print(pd.DataFrame([metric_row])[METRIC_DISPLAY_COLUMNS].to_string(index=False))


def main() -> None:
    """Train a nonlinear HistGradientBoosting baseline on a train sample."""
    validate_hgb_signature()
    print(f"sklearn version: {sklearn.__version__}")
    print(f"HistGradientBoostingClassifier signature: {inspect.signature(HistGradientBoostingClassifier)}")

    feature_columns = read_feature_columns()
    split_summary = read_split_summary()
    train_files = find_parquet_parts(TRAIN_DIR, "train")
    validation_files = find_parquet_parts(VALIDATION_DIR, "validation")

    train_schema, train_rows_metadata, train_row_counts = inspect_parquet_schema(
        train_files,
        feature_columns,
        "train",
    )
    validation_schema, validation_rows_metadata, _ = inspect_parquet_schema(
        validation_files,
        feature_columns,
        "validation",
    )
    if not validation_schema.equals(train_schema, check_metadata=False):
        raise ValueError("Train va validation co schema khac nhau.")
    validate_split_summary_rows(split_summary, train_rows_metadata, validation_rows_metadata)

    print(f"Train rows metadata: {train_rows_metadata:,}")
    print(f"Validation rows metadata: {validation_rows_metadata:,}")

    x_sample, y_sample, sampling_seconds, train_labels = create_training_sample(
        train_files,
        train_row_counts,
        feature_columns,
        train_rows_metadata,
    )
    del train_labels
    sample_summary_df = training_sample_summary(y_sample)
    print("\nSample ready:")
    print(sample_summary_df.to_string(index=False))

    pipeline = make_classifier_pipeline()
    print("\nFitting HistGradientBoostingClassifier...")
    training_seconds = fit_model(pipeline, x_sample, y_sample)
    classifier = pipeline.named_steps["classifier"]
    n_iter = int(getattr(classifier, "n_iter_", 0))
    print(f"Fit done. n_iter_={n_iter}")

    (
        y_true,
        y_pred,
        probability_attack,
        model_inference_seconds,
        validation_total_seconds,
        validation_rows,
    ) = evaluate_validation(pipeline, validation_files, feature_columns)
    if validation_rows != validation_rows_metadata:
        raise ValueError("Validation rows khi danh gia khong khop metadata.")

    metric_row = compute_metrics(
        y_true,
        y_pred,
        probability_attack,
        sampling_seconds,
        training_seconds,
        model_inference_seconds,
        validation_total_seconds,
        validation_rows,
    )
    metric_row["n_iter"] = n_iter
    validate_metric_ranges(metric_row)

    save_model_and_metadata(pipeline, feature_columns, y_sample, validation_rows)
    validate_saved_pipeline(pipeline, validation_files, feature_columns)
    save_reports(metric_row, sample_summary_df)
    print_final_summary(metric_row, sample_summary_df, sampling_seconds, training_seconds, n_iter)

    print(f"\nDa luu model: {MODEL_PATH}")
    print(f"Da luu metadata: {METADATA_PATH}")
    print(f"Da luu metrics: {METRICS_PATH}")
    print(f"Da luu confusion matrix: {CONFUSION_MATRIX_PATH}")
    print(f"Da luu sample summary: {SAMPLE_SUMMARY_PATH}")


if __name__ == "__main__":
    main()

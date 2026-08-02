from __future__ import annotations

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
from sklearn.linear_model import SGDClassifier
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
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = PROJECT_ROOT / "data" / "processed" / "CICIDS2017_splits" / "train"
VALIDATION_DIR = (
    PROJECT_ROOT / "data" / "processed" / "CICIDS2017_splits" / "validation"
)
REPORT_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"
FEATURE_COLUMNS_PATH = REPORT_DIR / "final_feature_columns.txt"
SPLIT_SUMMARY_PATH = REPORT_DIR / "split_summary.csv"

MODEL_PATH = MODEL_DIR / "sgd_logistic_baseline.joblib"
METADATA_PATH = MODEL_DIR / "sgd_logistic_baseline_metadata.json"
METRICS_PATH = REPORT_DIR / "baseline_validation_metrics.csv"
CONFUSION_MATRIX_PATH = REPORT_DIR / "baseline_confusion_matrix.csv"

LABEL_COLUMN = "Label"
BINARY_LABEL_COLUMN = "BinaryLabel"
SOURCE_FILE_COLUMN = "SourceFile"
EXPECTED_FEATURE_COUNT = 69
RANDOM_STATE = 42
EPOCHS = 3
THRESHOLD = 0.5
MODEL_NAME = "sgd_logistic_baseline"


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
    """Read the exact ordered 69 ML feature columns."""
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
        feature for feature, count in Counter(feature_columns).items() if count > 1
    ]
    if duplicate_features:
        raise ValueError(f"Feature list co ten trung nhau: {duplicate_features}")

    forbidden = {LABEL_COLUMN, BINARY_LABEL_COLUMN, SOURCE_FILE_COLUMN}
    leaked_columns = forbidden.intersection(feature_columns)
    if leaked_columns:
        raise ValueError(
            f"Feature list chua cot khong duoc dung: {sorted(leaked_columns)}"
        )
    return feature_columns


def read_split_summary() -> pd.DataFrame:
    """Read split_summary.csv and validate required columns."""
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

    required_splits = {"train", "validation"}
    observed_splits = set(summary["split"].astype(str))
    if not required_splits.issubset(observed_splits):
        raise ValueError("split_summary.csv can co it nhat train va validation.")
    return summary


def split_summary_rows(summary: pd.DataFrame, split_name: str) -> int:
    """Return row count for one split from split_summary.csv."""
    rows = summary.loc[summary["split"].astype(str) == split_name, "rows"]
    if len(rows) != 1:
        raise ValueError(f"split_summary.csv phai co dung mot dong cho {split_name}.")
    return int(rows.iloc[0])


def validate_split_summary_rows(
    summary: pd.DataFrame,
    train_rows_metadata: int,
    validation_rows_metadata: int,
) -> None:
    """Compare split_summary row counts with Parquet metadata before training."""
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


def find_parquet_parts(directory: Path, split_name: str) -> list[Path]:
    """Find Parquet parts for a split without touching the test split."""
    parquet_files = sorted(directory.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"Khong tim thay file Parquet cho split {split_name}: {directory}"
        )
    return parquet_files


def expected_schema(feature_columns: list[str]) -> list[str]:
    """Full schema expected in train/validation part files."""
    return feature_columns + [LABEL_COLUMN, BINARY_LABEL_COLUMN, SOURCE_FILE_COLUMN]


def model_input_columns(feature_columns: list[str]) -> list[str]:
    """Columns that are actually read for scaler, training, and validation."""
    return feature_columns + [BINARY_LABEL_COLUMN]


def inspect_parquet_schema(
    parquet_files: list[Path],
    feature_columns: list[str],
    split_name: str,
) -> tuple[pa.Schema, int]:
    """Validate full Parquet schema using metadata and count rows."""
    expected_columns = expected_schema(feature_columns)
    first_schema = pq.ParquetFile(parquet_files[0]).schema_arrow
    if first_schema.names != expected_columns:
        raise ValueError(f"Schema {split_name} khong khop thu tu feature da khai bao.")

    total_rows = 0
    for parquet_file in parquet_files:
        parquet = pq.ParquetFile(parquet_file)
        if not parquet.schema_arrow.equals(first_schema, check_metadata=False):
            raise ValueError(f"{parquet_file.name} co schema khac part dau tien.")
        total_rows += parquet.metadata.num_rows

    if total_rows == 0:
        raise ValueError(f"Split {split_name} khong co dong.")
    return first_schema, total_rows


def validate_feature_frame(
    df: pd.DataFrame,
    feature_columns: list[str],
    split_name: str,
    part_name: str,
) -> np.ndarray:
    """Validate the reduced model input frame and return X as float32."""
    if list(df.columns) != model_input_columns(feature_columns):
        raise ValueError(f"{part_name} cua {split_name} co schema con sai.")

    forbidden_present = {LABEL_COLUMN, SOURCE_FILE_COLUMN}.intersection(df.columns)
    if forbidden_present:
        raise ValueError(f"Model input dang doc cot cam: {sorted(forbidden_present)}")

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
        raise ValueError(f"{part_name} cua {split_name} con NaN hoac +/-inf trong feature.")
    return x


def load_part(
    parquet_file: Path,
    feature_columns: list[str],
    split_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Read only 69 features plus BinaryLabel from one Parquet part."""
    columns = model_input_columns(feature_columns)
    df = pd.read_parquet(parquet_file, columns=columns, engine="pyarrow")
    x = validate_feature_frame(df, feature_columns, split_name, parquet_file.name)
    y = df[BINARY_LABEL_COLUMN].to_numpy(dtype=np.int8, copy=False)
    return x, y


def fit_scaler(
    train_files: list[Path],
    feature_columns: list[str],
) -> tuple[StandardScaler, int, float]:
    """Pass 1: fit StandardScaler only on train with partial_fit."""
    scaler = StandardScaler()
    train_rows = 0
    start_time = time.perf_counter()

    for part_index, parquet_file in enumerate(train_files, start=1):
        x, _ = load_part(parquet_file, feature_columns, "train")
        scaler.partial_fit(x)
        train_rows += len(x)
        print(f"[scaler] part {part_index}/{len(train_files)}: {parquet_file.name}")

    elapsed = time.perf_counter() - start_time
    return scaler, train_rows, elapsed


def row_permutation_seed(epoch: int, file_index: int) -> np.random.SeedSequence:
    """Create a deterministic row-shuffle seed for one epoch and input part."""
    return np.random.SeedSequence([RANDOM_STATE, epoch, int(file_index)])


def train_classifier(
    train_files: list[Path],
    feature_columns: list[str],
    scaler: StandardScaler,
) -> tuple[SGDClassifier, float, int]:
    """Pass 2: train SGD Logistic by part for several deterministic epochs."""
    classifier = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        random_state=RANDOM_STATE,
        learning_rate="optimal",
        average=True,
    )
    file_rng = np.random.default_rng(RANDOM_STATE)
    classes = np.array([0, 1], dtype=np.int8)
    first_batch = True
    trained_rows = 0
    start_time = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        order = file_rng.permutation(len(train_files))
        print(f"[train] epoch {epoch}/{EPOCHS}")
        for step, file_index in enumerate(order, start=1):
            parquet_file = train_files[int(file_index)]
            x, y = load_part(parquet_file, feature_columns, "train")

            row_rng = np.random.default_rng(row_permutation_seed(epoch, int(file_index)))
            row_order = row_rng.permutation(len(y))
            x = x[row_order]
            y = y[row_order]

            x_scaled = scaler.transform(x).astype(np.float32, copy=False)
            if first_batch:
                classifier.partial_fit(x_scaled, y, classes=classes)
                first_batch = False
            else:
                classifier.partial_fit(x_scaled, y)
            trained_rows += len(y)
            print(
                f"[train] epoch {epoch}/{EPOCHS}, "
                f"part {step}/{len(train_files)}: {parquet_file.name}"
            )

    elapsed = time.perf_counter() - start_time
    return classifier, elapsed, trained_rows


def get_attack_probability(
    pipeline: Pipeline,
    x: np.ndarray,
) -> np.ndarray:
    """Return predict_proba probability for ATTACK=1."""
    classifier = pipeline.named_steps["classifier"]
    if not hasattr(classifier, "classes_"):
        raise ValueError("Classifier chua co classes_.")

    classes = list(classifier.classes_)
    if classes != [0, 1]:
        raise ValueError(f"Thu tu classes_ phai la [0, 1], hien la {classes}.")

    probabilities = pipeline.predict_proba(x)
    if probabilities.shape[1] != 2:
        raise ValueError(f"predict_proba phai tra 2 cot, hien la {probabilities.shape}.")
    return probabilities[:, classes.index(1)]


def evaluate_validation(
    validation_files: list[Path],
    feature_columns: list[str],
    pipeline: Pipeline,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int]:
    """Evaluate validation by part and separate IO+validation time from model time."""
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []
    probability_parts: list[np.ndarray] = []
    validation_rows = 0
    model_inference_seconds = 0.0
    total_start_time = time.perf_counter()

    for part_index, parquet_file in enumerate(validation_files, start=1):
        x, y = load_part(parquet_file, feature_columns, "validation")

        predict_start_time = time.perf_counter()
        probabilities = get_attack_probability(pipeline, x)
        model_inference_seconds += time.perf_counter() - predict_start_time

        predictions = (probabilities >= THRESHOLD).astype(np.int8)
        y_true_parts.append(y.copy())
        y_pred_parts.append(predictions)
        probability_parts.append(probabilities.astype(np.float32, copy=False))
        validation_rows += len(y)
        print(f"[validation] part {part_index}/{len(validation_files)}: {parquet_file.name}")

    validation_total_seconds = time.perf_counter() - total_start_time
    y_true = np.concatenate(y_true_parts)
    y_pred = np.concatenate(y_pred_parts)
    y_probability_attack = np.concatenate(probability_parts)
    return (
        y_true,
        y_pred,
        y_probability_attack,
        model_inference_seconds,
        validation_total_seconds,
        validation_rows,
    )


def safe_metric(metric_name: str, metric_func: Any, *args: Any, **kwargs: Any) -> float:
    """Compute a metric, returning NaN instead of failing on undefined cases."""
    try:
        value = metric_func(*args, **kwargs)
    except ValueError as error:
        print(f"[metric] {metric_name} khong tinh duoc: {error}")
        return float("nan")
    return float(value)


def compute_metrics(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    fit_scaler_seconds: float,
    train_seconds: float,
    model_inference_seconds: float,
    validation_total_seconds: float,
    train_rows: int,
    validation_rows: int,
) -> dict[str, float | int | str]:
    """Compute all validation metrics for one model row."""
    labels = [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    false_positive_rate = fp / (fp + tn) if (fp + tn) else float("nan")
    false_negative_rate = fn / (fn + tp) if (fn + tp) else float("nan")
    flows_per_second = (
        validation_rows / model_inference_seconds
        if model_inference_seconds > 0
        else float("nan")
    )

    return {
        "model": model_name,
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
        "specificity": specificity,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "roc_auc": safe_metric("roc_auc", roc_auc_score, y_true, y_score),
        "average_precision": safe_metric(
            "average_precision",
            average_precision_score,
            y_true,
            y_score,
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
        "fit_scaler_seconds": fit_scaler_seconds,
        "train_seconds": train_seconds,
        "model_inference_seconds": model_inference_seconds,
        "validation_total_seconds": validation_total_seconds,
        "flows_per_second": flows_per_second,
        "epochs": EPOCHS,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
    }


def validate_metric_ranges(metrics: list[dict[str, float | int | str]]) -> None:
    """Validate metric domains and confusion-matrix totals."""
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
    for row in metrics:
        for metric_name in bounded_metric_names:
            value = row[metric_name]
            if isinstance(value, float) and np.isnan(value):
                continue
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(
                    f"Metric {metric_name} cua {row['model']} ngoai [0, 1]: {value}"
                )

        mcc = row["matthews_corrcoef"]
        if not (isinstance(mcc, float) and np.isnan(mcc)) and not -1.0 <= float(mcc) <= 1.0:
            raise ValueError(f"MCC cua {row['model']} ngoai [-1, 1]: {mcc}")

        confusion_total = int(row["TN"]) + int(row["FP"]) + int(row["FN"]) + int(row["TP"])
        if confusion_total != int(row["validation_rows"]):
            raise ValueError(
                f"Confusion matrix cua {row['model']} khong bang so dong validation."
            )


def save_reports(metrics: list[dict[str, float | int | str]]) -> None:
    """Write validation metrics and confusion matrix reports."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")

    confusion_rows = [
        {
            "model": row["model"],
            "TN": row["TN"],
            "FP": row["FP"],
            "FN": row["FN"],
            "TP": row["TP"],
        }
        for row in metrics
    ]
    pd.DataFrame(confusion_rows).to_csv(
        CONFUSION_MATRIX_PATH,
        index=False,
        encoding="utf-8-sig",
    )


def print_final_metrics_table(metrics: list[dict[str, float | int | str]]) -> None:
    """Print a compact final validation table after future training runs."""
    table = pd.DataFrame(metrics)[METRIC_DISPLAY_COLUMNS]
    print("\nVALIDATION METRICS")
    print(table.to_string(index=False))


def save_model_and_metadata(
    pipeline: Pipeline,
    feature_columns: list[str],
    train_rows: int,
    validation_rows: int,
) -> None:
    """Save the fitted Pipeline and metadata."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    classifier = pipeline.named_steps["classifier"]
    metadata = {
        "model_name": MODEL_NAME,
        "feature_columns": feature_columns,
        "target_column": BINARY_LABEL_COLUMN,
        "threshold": THRESHOLD,
        "random_state": RANDOM_STATE,
        "epochs": EPOCHS,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "sklearn_version": sklearn.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_parameters": classifier.get_params(),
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
    """Reload the saved model and compare predictions on one small validation batch."""
    if not validation_files:
        raise ValueError("Khong co validation file de kiem tra model da luu.")

    x, _ = load_part(validation_files[0], feature_columns, "validation")
    sample = x[: min(512, len(x))]
    if len(sample) == 0:
        raise ValueError("Batch validation kiem tra bi rong.")

    original_probability = get_attack_probability(pipeline, sample)
    loaded_pipeline = joblib.load(MODEL_PATH)
    loaded_probability = get_attack_probability(loaded_pipeline, sample)

    if not np.allclose(original_probability, loaded_probability):
        raise ValueError("Pipeline sau khi load du doan khac pipeline truoc khi luu.")


def main() -> None:
    """Train the first SGD Logistic BENIGN/ATTACK baseline."""
    feature_columns = read_feature_columns()
    split_summary = read_split_summary()
    train_files = find_parquet_parts(TRAIN_DIR, "train")
    validation_files = find_parquet_parts(VALIDATION_DIR, "validation")

    train_schema, train_rows_metadata = inspect_parquet_schema(
        train_files,
        feature_columns,
        "train",
    )
    validation_schema, validation_rows_metadata = inspect_parquet_schema(
        validation_files,
        feature_columns,
        "validation",
    )
    if not validation_schema.equals(train_schema, check_metadata=False):
        raise ValueError("Train va validation co schema khac nhau.")

    validate_split_summary_rows(
        split_summary,
        train_rows_metadata,
        validation_rows_metadata,
    )

    print(f"Train parts: {len(train_files)}, rows metadata: {train_rows_metadata:,}")
    print(
        f"Validation parts: {len(validation_files)}, "
        f"rows metadata: {validation_rows_metadata:,}"
    )
    print(split_summary[split_summary["split"].isin(["train", "validation"])])

    scaler, train_rows_scaler, scaler_seconds = fit_scaler(train_files, feature_columns)
    if train_rows_scaler != train_rows_metadata:
        raise ValueError("So dong fit scaler khong khop metadata train.")

    classifier, train_seconds, trained_rows = train_classifier(
        train_files,
        feature_columns,
        scaler,
    )
    expected_trained_rows = train_rows_metadata * EPOCHS
    if trained_rows != expected_trained_rows:
        raise ValueError("So dong train qua cac epoch khong khop ky vong.")

    pipeline = Pipeline(
        steps=[
            ("scaler", scaler),
            ("classifier", classifier),
        ]
    )

    (
        y_true,
        y_pred,
        y_probability_attack,
        model_inference_seconds,
        validation_total_seconds,
        validation_rows,
    ) = evaluate_validation(validation_files, feature_columns, pipeline)
    if validation_rows != validation_rows_metadata:
        raise ValueError("So dong validation khi danh gia khong khop metadata.")

    dummy_pred = np.zeros_like(y_true, dtype=np.int8)
    dummy_score = np.zeros_like(y_true, dtype=np.float32)

    metrics = [
        compute_metrics(
            "dummy_majority",
            y_true,
            dummy_pred,
            dummy_score,
            0.0,
            0.0,
            0.0,
            0.0,
            train_rows_metadata,
            validation_rows,
        ),
        compute_metrics(
            "sgd_logistic",
            y_true,
            y_pred,
            y_probability_attack,
            scaler_seconds,
            train_seconds,
            model_inference_seconds,
            validation_total_seconds,
            train_rows_metadata,
            validation_rows,
        ),
    ]
    validate_metric_ranges(metrics)

    save_model_and_metadata(pipeline, feature_columns, train_rows_metadata, validation_rows)
    validate_saved_pipeline(pipeline, validation_files, feature_columns)
    save_reports(metrics)
    print_final_metrics_table(metrics)

    print(f"Da luu model: {MODEL_PATH}")
    print(f"Da luu metadata: {METADATA_PATH}")
    print(f"Da luu metrics: {METRICS_PATH}")
    print(f"Da luu confusion matrix: {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()

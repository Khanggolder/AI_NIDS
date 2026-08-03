"""Train va danh gia mot fold HGB source-holdout tu train split.

Moi lan chay chi xu ly mot SourceFile holdout. Du lieu holdout va du lieu
huan luyen deu lay tu train split; SourceFile chi dung de chia nhom va khong
bao gio duoc dua vao feature.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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
TRAIN_DIR = PROJECT_ROOT / "data" / "processed" / "CICIDS2017_splits" / "train"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUT_DIR = REPORTS_DIR / "source_holdout"

FEATURE_COLUMNS_PATH = REPORTS_DIR / "final_feature_columns.txt"
SPLIT_SUMMARY_PATH = REPORTS_DIR / "split_summary.csv"
TRAIN_SOURCE_SUMMARY_PATH = REPORTS_DIR / "train_source_summary.csv"
TRAIN_SOURCE_LABEL_DISTRIBUTION_PATH = REPORTS_DIR / "train_source_label_distribution.csv"
SOURCE_HOLDOUT_LABEL_COVERAGE_PATH = REPORTS_DIR / "source_holdout_label_coverage.csv"
SOURCE_HOLDOUT_FOLD_PLAN_PATH = REPORTS_DIR / "source_holdout_fold_plan.csv"

LABEL_COLUMN = "Label"
BINARY_LABEL_COLUMN = "BinaryLabel"
SOURCE_FILE_COLUMN = "SourceFile"
METADATA_COLUMNS = [SOURCE_FILE_COLUMN, LABEL_COLUMN, BINARY_LABEL_COLUMN]
EXPECTED_FEATURE_COUNT = 69
TRAIN_SAMPLE_SIZE = 500_000
RANDOM_STATE = 42
THRESHOLD = 0.5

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

METRICS_COLUMNS = [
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
    "remaining_train_rows",
    "train_sample_rows",
    "holdout_rows",
    "n_iter",
    "metadata_pass_seconds",
    "feature_fill_seconds",
    "training_seconds",
    "inference_seconds",
    "holdout_total_evaluation_seconds",
    "flows_per_second",
]


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(
        description="Train/evaluate one HGB source-holdout fold from train split."
    )
    parser.add_argument(
        "--list-folds",
        action="store_true",
        help="List available source-holdout folds without reading feature Parquet.",
    )
    parser.add_argument(
        "--fold-index",
        type=int,
        help="1-based fold index from reports/source_holdout_fold_plan.csv.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing reports for the selected fold.",
    )
    args = parser.parse_args()
    if args.list_folds and args.fold_index is not None:
        raise ValueError("Chi dung mot trong hai tuy chon: --list-folds hoac --fold-index.")
    if not args.list_folds and args.fold_index is None:
        raise ValueError("Can truyen --list-folds hoac --fold-index.")
    return args


def require_columns(df: pd.DataFrame, path: Path, columns: list[str]) -> None:
    """Kiem tra cot bat buoc trong report."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{path} thieu cot bat buoc: {missing}")


def require_int(value: Any, field_name: str) -> int:
    """Chuyen gia tri report sang int ro rang."""
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number) or not float(number).is_integer():
        raise ValueError(f"{field_name} khong phai so nguyen hop le: {value!r}")
    return int(number)


def require_float(value: Any, field_name: str) -> float:
    """Chuyen gia tri report sang float ro rang."""
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        raise ValueError(f"{field_name} khong phai so thuc hop le: {value!r}")
    return float(number)


def read_feature_columns() -> list[str]:
    """Doc thu tu 69 feature tu report."""
    if not FEATURE_COLUMNS_PATH.exists():
        raise FileNotFoundError(f"Khong tim thay {FEATURE_COLUMNS_PATH}")
    feature_columns = [
        line.strip()
        for line in FEATURE_COLUMNS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(feature_columns) != EXPECTED_FEATURE_COUNT:
        raise ValueError(f"Can {EXPECTED_FEATURE_COUNT} feature, hien co {len(feature_columns)}.")
    duplicated = sorted({name for name in feature_columns if feature_columns.count(name) > 1})
    if duplicated:
        raise ValueError(f"Feature bi trung: {duplicated}")
    forbidden = set(METADATA_COLUMNS).intersection(feature_columns)
    if forbidden:
        raise ValueError(f"Metadata khong duoc la feature: {sorted(forbidden)}")
    return feature_columns


def read_csv_report(path: Path, required_columns: list[str]) -> pd.DataFrame:
    """Doc CSV report nguon va kiem tra cot."""
    if not path.exists():
        raise FileNotFoundError(f"Thieu report nguon: {path}")
    df = pd.read_csv(path)
    require_columns(df, path, required_columns)
    return df


def read_reports() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Doc cac report thiet ke fold source-holdout."""
    split_summary = read_csv_report(
        SPLIT_SUMMARY_PATH,
        ["split", "rows", "benign_rows", "attack_rows"],
    )
    source_summary = read_csv_report(
        TRAIN_SOURCE_SUMMARY_PATH,
        [
            "SourceFile",
            "rows",
            "benign_rows",
            "attack_rows",
            "supports_binary_metrics",
        ],
    )
    label_distribution = read_csv_report(
        TRAIN_SOURCE_LABEL_DISTRIBUTION_PATH,
        ["SourceFile", "Label", "BinaryLabel", "rows"],
    )
    coverage = read_csv_report(
        SOURCE_HOLDOUT_LABEL_COVERAGE_PATH,
        [
            "holdout_source",
            "Label",
            "BinaryLabel",
            "holdout_rows",
            "coverage_type",
        ],
    )
    fold_plan = read_csv_report(
        SOURCE_HOLDOUT_FOLD_PLAN_PATH,
        [
            "holdout_source",
            "holdout_rows",
            "holdout_benign_rows",
            "holdout_attack_rows",
            "supports_binary_metrics",
            "attack_label_count",
            "seen_attack_label_count",
            "unseen_attack_label_count",
            "seen_attack_rows",
            "unseen_attack_rows",
            "remaining_train_rows",
            "remaining_benign_rows",
            "remaining_attack_rows",
            "eligible_for_hgb_holdout",
        ],
    )
    return split_summary, source_summary, label_distribution, coverage, fold_plan


def validate_hgb_signature() -> None:
    """Dam bao sklearn hien tai ho tro tham so HGB can dung."""
    signature = inspect.signature(HistGradientBoostingClassifier)
    missing = sorted(set(HGB_PARAMS) - set(signature.parameters))
    if missing:
        raise ValueError(
            "HistGradientBoostingClassifier khong ho tro tham so "
            f"{missing}. Signature: {signature}"
        )


def train_row_from_split_summary(split_summary: pd.DataFrame) -> pd.Series:
    """Lay dung mot dong split train."""
    train_rows = split_summary[split_summary["split"] == "train"]
    if len(train_rows) != 1:
        raise ValueError(f"{SPLIT_SUMMARY_PATH} phai co dung 1 dong split='train'.")
    return train_rows.iloc[0]


def select_fold(fold_plan: pd.DataFrame, fold_index: int) -> pd.Series:
    """Lay fold theo thu tu dong trong source_holdout_fold_plan.csv."""
    if fold_index < 1 or fold_index > len(fold_plan):
        raise ValueError(f"fold-index phai nam trong [1, {len(fold_plan)}].")
    row = fold_plan.iloc[fold_index - 1]
    if not bool(row["eligible_for_hgb_holdout"]):
        raise ValueError(f"Fold {fold_index} khong eligible_for_hgb_holdout=True.")
    return row


def list_folds(fold_plan: pd.DataFrame) -> None:
    """In danh sach fold ma khong doc feature Parquet."""
    rows = fold_plan.copy()
    rows.insert(0, "fold_index", np.arange(1, len(rows) + 1))
    columns = [
        "fold_index",
        "holdout_source",
        "holdout_rows",
        "holdout_benign_rows",
        "holdout_attack_rows",
        "unseen_attack_label_count",
    ]
    print(rows[columns].to_string(index=False))


def find_train_parts() -> list[Path]:
    """Tim Parquet part cua train split."""
    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Khong tim thay train split: {TRAIN_DIR}")
    parts = sorted(TRAIN_DIR.glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"Khong tim thay Parquet part trong {TRAIN_DIR}")
    return parts


def inspect_parquet_metadata(parts: list[Path], feature_columns: list[str]) -> tuple[int, list[int]]:
    """Kiem tra schema train bang metadata va tra ve tong row/row count tung part."""
    total_rows = 0
    row_counts: list[int] = []
    expected_schema: list[str] | None = None
    expected_columns = set(feature_columns).union(METADATA_COLUMNS)

    for part in parts:
        parquet_file = pq.ParquetFile(part)
        schema_names = list(parquet_file.schema_arrow.names)
        if expected_schema is None:
            expected_schema = schema_names
        elif schema_names != expected_schema:
            raise ValueError(f"Schema cua {part.name} khong khop part dau tien.")

        missing = sorted(expected_columns.difference(schema_names))
        if missing:
            raise ValueError(f"{part.name} thieu cot bat buoc: {missing}")

        rows = parquet_file.metadata.num_rows
        row_counts.append(rows)
        total_rows += rows

    return total_rows, row_counts


def build_source_mapping(source_summary: pd.DataFrame) -> dict[str, int]:
    """Tao mapping SourceFile -> int8 code theo thu tu report summary."""
    sources = source_summary["SourceFile"].astype(str).str.strip().tolist()
    if any(source == "" for source in sources):
        raise ValueError("train_source_summary co SourceFile rong.")
    if len(sources) != len(set(sources)):
        raise ValueError("train_source_summary co SourceFile trung.")
    if len(sources) > np.iinfo(np.int8).max:
        raise ValueError("Qua nhieu SourceFile de ma hoa int8.")
    return {source: index for index, source in enumerate(sources)}


def build_label_mapping(label_distribution: pd.DataFrame) -> tuple[dict[str, int], dict[int, str], dict[str, int]]:
    """Tao Label -> code va Label -> BinaryLabel tu report phan bo nhan."""
    label_rows = label_distribution[["Label", "BinaryLabel"]].drop_duplicates()
    label_to_binary: dict[str, set[int]] = {}
    for _, row in label_rows.iterrows():
        label = str(row["Label"]).strip()
        binary_label = require_int(row["BinaryLabel"], f"BinaryLabel cua {label}")
        label_to_binary.setdefault(label, set()).add(binary_label)

    invalid = {label: values for label, values in label_to_binary.items() if len(values) != 1}
    if invalid:
        raise ValueError(f"Label anh xa den nhieu BinaryLabel: {invalid}")

    labels = sorted(label_to_binary)
    if len(labels) > np.iinfo(np.int16).max:
        raise ValueError("Qua nhieu Label de ma hoa int16.")
    label_to_code = {label: index for index, label in enumerate(labels)}
    code_to_label = {index: label for label, index in label_to_code.items()}
    clean_label_to_binary = {label: next(iter(values)) for label, values in label_to_binary.items()}
    if clean_label_to_binary.get("BENIGN") != 0:
        raise ValueError("BENIGN phai co BinaryLabel=0.")
    for label, binary_label in clean_label_to_binary.items():
        if label != "BENIGN" and binary_label != 1:
            raise ValueError(f"Label attack {label!r} phai co BinaryLabel=1.")
    return label_to_code, code_to_label, clean_label_to_binary


def validate_source_reports(
    split_summary: pd.DataFrame,
    source_summary: pd.DataFrame,
    label_distribution: pd.DataFrame,
    fold_plan: pd.DataFrame,
) -> int:
    """Doi chieu row count giua cac report source-holdout."""
    train_row = train_row_from_split_summary(split_summary)
    train_rows = require_int(train_row["rows"], "split_summary train rows")

    if int(source_summary["rows"].sum()) != train_rows:
        raise ValueError("Tong rows train_source_summary khong khop split_summary train.")
    if int(label_distribution["rows"].sum()) != train_rows:
        raise ValueError("Tong rows train_source_label_distribution khong khop train.")

    source_rows = dict(zip(source_summary["SourceFile"], source_summary["rows"]))
    label_source_rows = label_distribution.groupby("SourceFile")["rows"].sum().to_dict()
    if {str(k): int(v) for k, v in source_rows.items()} != {
        str(k): int(v) for k, v in label_source_rows.items()
    }:
        raise ValueError("Rows theo SourceFile giua summary va label_distribution khong khop.")

    if len(fold_plan) != len(source_summary):
        raise ValueError("source_holdout_fold_plan phai co mot dong cho moi SourceFile.")
    return train_rows


def metadata_pass(
    parts: list[Path],
    row_counts: list[int],
    source_to_code: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, int], float]:
    """Doc SourceFile/BinaryLabel toan train va ma hoa thanh mang nho."""
    start_time = time.perf_counter()
    total_rows = int(sum(row_counts))
    source_codes = np.empty(total_rows, dtype=np.int8)
    binary_labels = np.empty(total_rows, dtype=np.int8)
    source_counter = {source: 0 for source in source_to_code}

    offset = 0
    for part, rows in zip(parts, row_counts):
        table = pq.read_table(part, columns=[SOURCE_FILE_COLUMN, BINARY_LABEL_COLUMN])
        df = table.to_pandas()
        if len(df) != rows:
            raise ValueError(f"{part.name} co row count doc khac metadata.")
        if df[SOURCE_FILE_COLUMN].isna().any() or df[BINARY_LABEL_COLUMN].isna().any():
            raise ValueError(f"{part.name} co SourceFile hoac BinaryLabel NaN.")

        sources = df[SOURCE_FILE_COLUMN].astype(str).str.strip()
        if (sources == "").any():
            raise ValueError(f"{part.name} co SourceFile rong.")
        mapped_sources = sources.map(source_to_code)
        if mapped_sources.isna().any():
            unknown = sorted(sources[mapped_sources.isna()].unique().tolist())
            raise ValueError(f"{part.name} co SourceFile khong co trong report: {unknown}")

        binary = pd.to_numeric(df[BINARY_LABEL_COLUMN], errors="coerce")
        if binary.isna().any() or not binary.isin([0, 1]).all():
            raise ValueError(f"{part.name} co BinaryLabel ngoai 0/1.")

        end = offset + rows
        source_codes[offset:end] = mapped_sources.to_numpy(dtype=np.int8)
        binary_labels[offset:end] = binary.to_numpy(dtype=np.int8)
        for source, count in sources.value_counts().items():
            source_counter[str(source)] += int(count)
        offset = end

    return source_codes, binary_labels, source_counter, time.perf_counter() - start_time


def validate_metadata_counts(
    *,
    metadata_rows: int,
    expected_train_rows: int,
    source_counter: dict[str, int],
    source_summary: pd.DataFrame,
) -> None:
    """Kiem tra row count metadata voi cac report hien co."""
    if metadata_rows != expected_train_rows:
        raise ValueError(
            f"Tong Parquet metadata rows={metadata_rows:,} khong khop train rows={expected_train_rows:,}."
        )

    expected_source_rows = {
        str(row["SourceFile"]): require_int(row["rows"], f"rows cua {row['SourceFile']}")
        for _, row in source_summary.iterrows()
    }
    if source_counter != expected_source_rows:
        raise ValueError("Rows theo SourceFile doc tu Parquet khong khop train_source_summary.")


def source_code_for_holdout(source_to_code: dict[str, int], holdout_source: str) -> int:
    """Lay source code cho holdout source."""
    if holdout_source not in source_to_code:
        raise ValueError(f"Holdout source khong co trong source mapping: {holdout_source}")
    return source_to_code[holdout_source]


def select_sample_indices(
    *,
    source_codes: np.ndarray,
    binary_labels: np.ndarray,
    holdout_code: int,
    fold_row: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chon 500k global row indices tu remaining train, stratify theo BinaryLabel."""
    all_indices = np.arange(len(binary_labels), dtype=np.int64)
    holdout_mask = source_codes == holdout_code
    remaining_mask = ~holdout_mask
    holdout_indices = all_indices[holdout_mask]
    remaining_indices = all_indices[remaining_mask]
    remaining_labels = binary_labels[remaining_mask]

    if len(holdout_indices) != require_int(fold_row["holdout_rows"], "fold holdout_rows"):
        raise ValueError("So dong holdout tu metadata khong khop fold plan.")
    if len(remaining_indices) != require_int(fold_row["remaining_train_rows"], "fold remaining_train_rows"):
        raise ValueError("So dong remaining tu metadata khong khop fold plan.")
    if len(remaining_indices) < TRAIN_SAMPLE_SIZE:
        raise ValueError("Remaining train nho hon TRAIN_SAMPLE_SIZE.")
    if set(np.unique(remaining_labels).tolist()) != {0, 1}:
        raise ValueError("Remaining train phai co ca BinaryLabel 0 va 1.")

    sampled_indices, _ = train_test_split(
        remaining_indices,
        train_size=TRAIN_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
        stratify=remaining_labels,
    )
    sampled_indices = np.sort(sampled_indices.astype(np.int64))
    if len(sampled_indices) != TRAIN_SAMPLE_SIZE:
        raise ValueError("Sample khong dung 500.000 dong.")
    if np.any(source_codes[sampled_indices] == holdout_code):
        raise ValueError("Train sample bi lan holdout_source.")

    remaining_attack_rate = float(np.mean(remaining_labels == 1))
    sample_attack_rate = float(np.mean(binary_labels[sampled_indices] == 1))
    if abs(sample_attack_rate - remaining_attack_rate) * 100.0 > 0.1:
        raise ValueError("Ty le ATTACK cua sample lech qua 0.1 diem phan tram.")

    return sampled_indices, holdout_indices, remaining_indices


def validate_feature_frame(df: pd.DataFrame, feature_columns: list[str], part_name: str) -> np.ndarray:
    """Kiem tra feature numeric va finite, tra ve float32 matrix."""
    expected_columns = feature_columns + METADATA_COLUMNS
    if list(df.columns) != expected_columns:
        raise ValueError(f"{part_name} doc sai cot hoac sai thu tu.")
    feature_df = df[feature_columns]
    non_numeric = [
        column for column in feature_columns if not pd.api.types.is_numeric_dtype(feature_df[column])
    ]
    if non_numeric:
        raise ValueError(f"{part_name} co feature khong numeric: {non_numeric}")
    x = feature_df.to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(x).all():
        raise ValueError(f"{part_name} co feature NaN hoac +/-inf.")
    return x


def validate_metadata_columns(df: pd.DataFrame, part_name: str) -> tuple[pd.Series, pd.Series, np.ndarray]:
    """Kiem tra SourceFile/Label/BinaryLabel trong feature pass."""
    for column in METADATA_COLUMNS:
        if df[column].isna().any():
            raise ValueError(f"{part_name} co {column} NaN.")
    sources = df[SOURCE_FILE_COLUMN].astype(str).str.strip()
    labels = df[LABEL_COLUMN].astype(str).str.strip()
    if (sources == "").any() or (labels == "").any():
        raise ValueError(f"{part_name} co SourceFile hoac Label rong.")
    binary = pd.to_numeric(df[BINARY_LABEL_COLUMN], errors="coerce")
    if binary.isna().any() or not binary.isin([0, 1]).all():
        raise ValueError(f"{part_name} co BinaryLabel ngoai 0/1.")
    return sources, labels, binary.to_numpy(dtype=np.int8)


def fill_feature_arrays(
    *,
    parts: list[Path],
    row_counts: list[int],
    feature_columns: list[str],
    sampled_indices: np.ndarray,
    holdout_source: str,
    expected_holdout_rows: int,
    label_to_code: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Doc feature mot luot va fill train sample/holdout vao mang preallocated."""
    start_time = time.perf_counter()
    x_train = np.empty((TRAIN_SAMPLE_SIZE, len(feature_columns)), dtype=np.float32)
    y_train = np.empty(TRAIN_SAMPLE_SIZE, dtype=np.int8)
    x_holdout = np.empty((expected_holdout_rows, len(feature_columns)), dtype=np.float32)
    y_holdout = np.empty(expected_holdout_rows, dtype=np.int8)
    holdout_label_codes = np.empty(expected_holdout_rows, dtype=np.int16)

    sample_fill = 0
    holdout_fill = 0
    offset = 0
    read_columns = feature_columns + METADATA_COLUMNS

    for part_index, (part, rows) in enumerate(zip(parts, row_counts), start=1):
        part_end = offset + rows
        left = int(np.searchsorted(sampled_indices, offset, side="left"))
        right = int(np.searchsorted(sampled_indices, part_end, side="left"))
        sample_local_indices = sampled_indices[left:right] - offset

        table = pq.read_table(part, columns=read_columns)
        df = table.to_pandas()
        if len(df) != rows:
            raise ValueError(f"{part.name} co row count doc khac metadata.")

        x_part = validate_feature_frame(df, feature_columns, part.name)
        sources, labels, binary = validate_metadata_columns(df, part.name)

        if len(sample_local_indices) > 0:
            local = sample_local_indices.astype(np.int64)
            x_train[left:right] = x_part[local]
            y_train[left:right] = binary[local]
            if (sources.iloc[local] == holdout_source).any():
                raise ValueError("Train sample co chua holdout_source trong feature pass.")
            sample_fill += len(local)

        holdout_mask = (sources == holdout_source).to_numpy()
        holdout_count = int(np.sum(holdout_mask))
        if holdout_count:
            end = holdout_fill + holdout_count
            if end > expected_holdout_rows:
                raise ValueError("Holdout fill vuot qua holdout_rows trong fold plan.")
            holdout_labels = labels.loc[holdout_mask]
            label_codes = holdout_labels.map(label_to_code)
            if label_codes.isna().any():
                unknown = sorted(holdout_labels[label_codes.isna()].unique().tolist())
                raise ValueError(f"Holdout co Label khong co trong report: {unknown}")
            x_holdout[holdout_fill:end] = x_part[holdout_mask]
            y_holdout[holdout_fill:end] = binary[holdout_mask]
            holdout_label_codes[holdout_fill:end] = label_codes.to_numpy(dtype=np.int16)
            holdout_fill = end

        offset = part_end
        del table, df, x_part
        print(f"Filled part {part_index}/{len(parts)}: {part.name}")

    if sample_fill != TRAIN_SAMPLE_SIZE:
        raise ValueError(f"Da fill {sample_fill:,} sample rows, khong phai {TRAIN_SAMPLE_SIZE:,}.")
    if holdout_fill != expected_holdout_rows:
        raise ValueError(
            f"Da fill {holdout_fill:,} holdout rows, khong phai {expected_holdout_rows:,}."
        )
    if set(np.unique(y_train).tolist()) != {0, 1}:
        raise ValueError("Train sample phai co ca hai lop.")
    if not np.isfinite(x_train).all() or not np.isfinite(x_holdout).all():
        raise ValueError("Feature array con NaN hoac +/-inf.")

    return (
        x_train,
        y_train,
        x_holdout,
        y_holdout,
        holdout_label_codes,
        time.perf_counter() - start_time,
    )


def make_pipeline() -> Pipeline:
    """Tao Pipeline HGB dung cau hinh baseline, khong scaler."""
    validate_hgb_signature()
    return Pipeline([("classifier", HistGradientBoostingClassifier(**HGB_PARAMS))])


def get_attack_probability(pipeline: Pipeline, x: np.ndarray) -> np.ndarray:
    """Lay xac suat ATTACK=1 tu pipeline da fit."""
    classifier = pipeline.named_steps["classifier"]
    classes = list(getattr(classifier, "classes_", []))
    if classes != [0, 1]:
        raise ValueError(f"classifier.classes_ phai la [0, 1], hien la {classes}.")
    probabilities = pipeline.predict_proba(x)
    if probabilities.shape != (len(x), 2):
        raise ValueError(f"predict_proba shape sai: {probabilities.shape}")
    attack_probability = probabilities[:, classes.index(1)]
    if not np.isfinite(attack_probability).all():
        raise ValueError("Probability co NaN hoac +/-inf.")
    if not ((0.0 <= attack_probability) & (attack_probability <= 1.0)).all():
        raise ValueError("Probability nam ngoai [0, 1].")
    return attack_probability


def fit_pipeline(pipeline: Pipeline, x_train: np.ndarray, y_train: np.ndarray) -> float:
    """Fit pipeline va tra ve thoi gian huan luyen."""
    start_time = time.perf_counter()
    pipeline.fit(x_train, y_train)
    return time.perf_counter() - start_time


def compute_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probability_attack: np.ndarray,
    supports_binary_metrics: bool,
    fold_row: pd.Series,
    fold_index: int,
    metadata_pass_seconds: float,
    feature_fill_seconds: float,
    training_seconds: float,
    inference_seconds: float,
    n_iter: int,
) -> dict[str, Any]:
    """Tinh metric source-holdout, xu ly rieng fold BENIGN-only."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    false_positive_rate = fp / (fp + tn) if (fp + tn) else float("nan")
    false_negative_rate = fn / (fn + tp) if (fn + tp) else float("nan")
    flows_per_second = len(y_true) / inference_seconds if inference_seconds > 0 else float("nan")

    row: dict[str, Any] = {
        "fold_index": fold_index,
        "holdout_source": str(fold_row["holdout_source"]),
        "threshold": THRESHOLD,
        "supports_binary_metrics": bool(supports_binary_metrics),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_attack": float("nan"),
        "recall_attack": float("nan"),
        "f1_attack": float("nan"),
        "specificity": float(specificity),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float("nan"),
        "roc_auc": float("nan"),
        "average_precision": float("nan"),
        "matthews_corrcoef": float("nan"),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "remaining_train_rows": require_int(fold_row["remaining_train_rows"], "remaining_train_rows"),
        "train_sample_rows": TRAIN_SAMPLE_SIZE,
        "holdout_rows": len(y_true),
        "n_iter": n_iter,
        "metadata_pass_seconds": metadata_pass_seconds,
        "feature_fill_seconds": feature_fill_seconds,
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "holdout_total_evaluation_seconds": float("nan"),
        "flows_per_second": flows_per_second,
    }

    if supports_binary_metrics:
        row.update(
            {
                "precision_attack": float(
                    precision_score(y_true, y_pred, pos_label=1, zero_division=0)
                ),
                "recall_attack": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
                "f1_attack": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
                "false_negative_rate": float(false_negative_rate),
                "roc_auc": float(roc_auc_score(y_true, probability_attack)),
                "average_precision": float(average_precision_score(y_true, probability_attack)),
                "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
            }
        )

    return row


def build_training_summary(
    *,
    fold_index: int,
    holdout_source: str,
    fold_row: pd.Series,
    y_train: np.ndarray,
) -> pd.DataFrame:
    """Tao ba dong summary: remaining_train, sampled_train, holdout."""
    sampled_benign = int(np.sum(y_train == 0))
    sampled_attack = int(np.sum(y_train == 1))
    rows = [
        {
            "scope": "remaining_train",
            "rows": require_int(fold_row["remaining_train_rows"], "remaining_train_rows"),
            "benign_rows": require_int(fold_row["remaining_benign_rows"], "remaining_benign_rows"),
            "attack_rows": require_int(fold_row["remaining_attack_rows"], "remaining_attack_rows"),
        },
        {
            "scope": "sampled_train",
            "rows": len(y_train),
            "benign_rows": sampled_benign,
            "attack_rows": sampled_attack,
        },
        {
            "scope": "holdout",
            "rows": require_int(fold_row["holdout_rows"], "holdout_rows"),
            "benign_rows": require_int(fold_row["holdout_benign_rows"], "holdout_benign_rows"),
            "attack_rows": require_int(fold_row["holdout_attack_rows"], "holdout_attack_rows"),
        },
    ]
    for row in rows:
        total = int(row["rows"])
        row["fold_index"] = fold_index
        row["holdout_source"] = holdout_source
        row["benign_percentage"] = row["benign_rows"] / total * 100.0 if total else float("nan")
        row["attack_percentage"] = row["attack_rows"] / total * 100.0 if total else float("nan")

    columns = [
        "fold_index",
        "holdout_source",
        "scope",
        "rows",
        "benign_rows",
        "attack_rows",
        "benign_percentage",
        "attack_percentage",
    ]
    return pd.DataFrame(rows)[columns]


def coverage_lookup_for_source(coverage: pd.DataFrame, holdout_source: str) -> dict[tuple[str, int], str]:
    """Lay coverage_type theo (Label, BinaryLabel) cho holdout source."""
    subset = coverage[coverage["holdout_source"] == holdout_source]
    if subset.empty:
        raise ValueError(f"Khong co coverage cho holdout source {holdout_source}.")
    lookup: dict[tuple[str, int], str] = {}
    for _, row in subset.iterrows():
        label = str(row["Label"]).strip()
        binary_label = require_int(row["BinaryLabel"], f"coverage BinaryLabel {label}")
        coverage_type = str(row["coverage_type"]).strip()
        if coverage_type not in {"benign", "seen_attack", "unseen_attack"}:
            raise ValueError(f"coverage_type khong hop le: {coverage_type}")
        lookup[(label, binary_label)] = coverage_type
    return lookup


def build_per_label_metrics(
    *,
    fold_index: int,
    holdout_source: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    holdout_label_codes: np.ndarray,
    code_to_label: dict[int, str],
    label_to_binary: dict[str, int],
    coverage: pd.DataFrame,
) -> pd.DataFrame:
    """Tinh metric theo Label trong holdout."""
    coverage_lookup = coverage_lookup_for_source(coverage, holdout_source)
    rows: list[dict[str, Any]] = []

    for label_code in sorted(np.unique(holdout_label_codes).tolist()):
        label = code_to_label[int(label_code)]
        binary_label = label_to_binary[label]
        mask = holdout_label_codes == label_code
        rows_count = int(np.sum(mask))
        predicted_attack = int(np.sum(y_pred[mask] == 1))
        predicted_benign = int(np.sum(y_pred[mask] == 0))
        correct_rows = int(np.sum(y_pred[mask] == y_true[mask]))
        coverage_type = coverage_lookup.get((label, binary_label))
        if coverage_type is None:
            raise ValueError(f"Thieu coverage_type cho Label={label!r}, BinaryLabel={binary_label}.")
        if binary_label == 1 and coverage_type not in {"seen_attack", "unseen_attack"}:
            raise ValueError(f"Attack label {label!r} co coverage_type sai: {coverage_type}")

        rows.append(
            {
                "fold_index": fold_index,
                "holdout_source": holdout_source,
                "Label": label,
                "BinaryLabel": binary_label,
                "coverage_type": coverage_type,
                "rows": rows_count,
                "predicted_benign_rows": predicted_benign,
                "predicted_attack_rows": predicted_attack,
                "correct_rows": correct_rows,
                "error_rows": rows_count - correct_rows,
                "attack_detection_rate": (
                    predicted_attack / rows_count if binary_label == 1 else float("nan")
                ),
                "benign_false_positive_rate": (
                    predicted_attack / rows_count if binary_label == 0 else float("nan")
                ),
            }
        )

    return pd.DataFrame(rows)


def validate_metric_row(metric_row: dict[str, Any], fold_row: pd.Series) -> None:
    """Kiem tra confusion matrix va mien metric."""
    tn = int(metric_row["TN"])
    fp = int(metric_row["FP"])
    fn = int(metric_row["FN"])
    tp = int(metric_row["TP"])
    holdout_rows = int(metric_row["holdout_rows"])
    if tn + fp + fn + tp != holdout_rows:
        raise ValueError("Confusion matrix khong bang holdout_rows.")
    if tn + fp != require_int(fold_row["holdout_benign_rows"], "holdout_benign_rows"):
        raise ValueError("TN+FP khong bang holdout_benign_rows.")
    if fn + tp != require_int(fold_row["holdout_attack_rows"], "holdout_attack_rows"):
        raise ValueError("FN+TP khong bang holdout_attack_rows.")

    bounded = ["accuracy", "specificity", "false_positive_rate"]
    if bool(metric_row["supports_binary_metrics"]):
        bounded.extend(
            [
                "precision_attack",
                "recall_attack",
                "f1_attack",
                "false_negative_rate",
                "roc_auc",
                "average_precision",
            ]
        )
        mcc = float(metric_row["matthews_corrcoef"])
        if not np.isfinite(mcc) or not -1.0 <= mcc <= 1.0:
            raise ValueError("MCC nam ngoai mien hop le.")
    else:
        undefined = [
            "precision_attack",
            "recall_attack",
            "f1_attack",
            "false_negative_rate",
            "roc_auc",
            "average_precision",
            "matthews_corrcoef",
        ]
        if any(not pd.isna(metric_row[column]) for column in undefined):
            raise ValueError("Fold BENIGN-only phai ghi NaN cho metric khong xac dinh.")

    for column in bounded:
        value = float(metric_row[column])
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"Metric {column} ngoai [0, 1]: {value}")
    for column in [
        "metadata_pass_seconds",
        "feature_fill_seconds",
        "training_seconds",
        "inference_seconds",
    ]:
        value = float(metric_row[column])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Timing {column} khong hop le: {value}")


def expected_holdout_label_distribution(
    label_distribution: pd.DataFrame,
    holdout_source: str,
    expected_holdout_rows: int,
) -> dict[tuple[str, int], int]:
    """Lay phan bo Label/BinaryLabel mong doi cua holdout tu report nguon."""
    subset = label_distribution[
        label_distribution["SourceFile"].astype(str).str.strip() == holdout_source
    ].copy()
    if subset.empty:
        raise ValueError(f"Khong co label distribution cho holdout source {holdout_source}.")

    expected: dict[tuple[str, int], int] = {}
    label_to_binary: dict[str, int] = {}
    for _, row in subset.iterrows():
        label = str(row["Label"]).strip()
        binary_label = require_int(row["BinaryLabel"], f"BinaryLabel cua {label}")
        rows = require_int(row["rows"], f"rows cua {holdout_source}/{label}")
        if label == "":
            raise ValueError("Label trong train_source_label_distribution khong duoc rong.")
        key = (label, binary_label)
        if key in expected:
            raise ValueError(f"Label distribution bi trung khoa {key} cho {holdout_source}.")
        if label in label_to_binary and label_to_binary[label] != binary_label:
            raise ValueError(f"Label {label!r} co nhieu BinaryLabel trong holdout report.")
        expected[key] = rows
        label_to_binary[label] = binary_label

    total_expected = sum(expected.values())
    if total_expected != expected_holdout_rows:
        raise ValueError(
            f"Tong rows label distribution cua {holdout_source} la {total_expected}, "
            f"khong bang holdout_rows={expected_holdout_rows}."
        )
    return expected


def actual_per_label_distribution(per_label: pd.DataFrame) -> dict[tuple[str, int], int]:
    """Lay phan bo Label/BinaryLabel thuc te tu per-label metric."""
    actual: dict[tuple[str, int], int] = {}
    label_to_binary: dict[str, int] = {}
    for _, row in per_label.iterrows():
        label = str(row["Label"]).strip()
        binary_label = require_int(row["BinaryLabel"], f"per-label BinaryLabel cua {label}")
        rows = require_int(row["rows"], f"per-label rows cua {label}")
        key = (label, binary_label)
        if key in actual:
            raise ValueError(f"Per-label metrics bi trung khoa {key}.")
        if label in label_to_binary and label_to_binary[label] != binary_label:
            raise ValueError(f"Per-label Label {label!r} co nhieu BinaryLabel.")
        actual[key] = rows
        label_to_binary[label] = binary_label
    return actual


def validate_per_label(
    per_label: pd.DataFrame,
    metric_row: dict[str, Any],
    fold_row: pd.Series,
    label_distribution: pd.DataFrame,
    holdout_source: str,
) -> None:
    """Kiem tra tong per-label, coverage va tung Label theo report nguon."""
    if int(per_label["rows"].sum()) != int(metric_row["holdout_rows"]):
        raise ValueError("Tong rows per-label khong bang holdout_rows.")

    expected = expected_holdout_label_distribution(
        label_distribution,
        holdout_source,
        require_int(fold_row["holdout_rows"], "holdout_rows"),
    )
    actual = actual_per_label_distribution(per_label)
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        raise ValueError(f"Per-label metrics thieu Label/BinaryLabel: {missing}")
    if extra:
        raise ValueError(f"Per-label metrics co Label/BinaryLabel du: {extra}")
    for key, expected_rows in expected.items():
        actual_rows = actual[key]
        if actual_rows != expected_rows:
            raise ValueError(
                f"Rows per-label cua {key} la {actual_rows}, khong bang report {expected_rows}."
            )

    for _, row in per_label.iterrows():
        if int(row["predicted_benign_rows"]) + int(row["predicted_attack_rows"]) != int(row["rows"]):
            raise ValueError(f"Prediction per-label khong khop rows cho {row['Label']}.")
        if int(row["correct_rows"]) + int(row["error_rows"]) != int(row["rows"]):
            raise ValueError(f"Correct/error per-label khong khop rows cho {row['Label']}.")

    seen_rows = int(per_label.loc[per_label["coverage_type"] == "seen_attack", "rows"].sum())
    unseen_rows = int(per_label.loc[per_label["coverage_type"] == "unseen_attack", "rows"].sum())
    if seen_rows != require_int(fold_row["seen_attack_rows"], "seen_attack_rows"):
        raise ValueError("seen_attack_rows per-label khong khop fold plan.")
    if unseen_rows != require_int(fold_row["unseen_attack_rows"], "unseen_attack_rows"):
        raise ValueError("unseen_attack_rows per-label khong khop fold plan.")


def validate_evaluation_timing(metric_row: dict[str, Any]) -> None:
    """Kiem tra timing tong evaluation sau khi da gan gia tri cuoi cung."""
    total = float(metric_row["holdout_total_evaluation_seconds"])
    inference = float(metric_row["inference_seconds"])
    if not np.isfinite(total) or total < 0:
        raise ValueError(f"holdout_total_evaluation_seconds khong hop le: {total}")
    if total < inference:
        raise ValueError(
            "holdout_total_evaluation_seconds phai >= inference_seconds vi bao gom "
            "predict_proba, threshold, metrics va validation."
        )


def safe_slug(source_file: str) -> str:
    """Tao slug an toan tu SourceFile, khong phu thuoc path Windows."""
    name = Path(source_file).name.lower()
    for suffix in [".csv", ".pcap_iscx", ".pcap"]:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    slug = re.sub(r"[^a-z0-9]+", "-", name).strip("-")
    return slug or "source"


def output_paths(fold_index: int, holdout_source: str) -> dict[str, Path]:
    """Tao cac output path cho fold."""
    prefix = f"fold_{fold_index:02d}_{safe_slug(holdout_source)}"
    return {
        "metrics": OUTPUT_DIR / f"{prefix}_metrics.csv",
        "confusion_matrix": OUTPUT_DIR / f"{prefix}_confusion_matrix.csv",
        "per_label_metrics": OUTPUT_DIR / f"{prefix}_per_label_metrics.csv",
        "training_summary": OUTPUT_DIR / f"{prefix}_training_summary.csv",
        "metadata": OUTPUT_DIR / f"{prefix}_metadata.json",
    }


def prepare_outputs(paths: dict[str, Path], overwrite: bool) -> None:
    """Kiem tra output ton tai va xu ly overwrite co kiem soat."""
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output fold da ton tai, hay dung --overwrite neu muon ghi de: "
            + ", ".join(str(path) for path in existing)
        )
    for path in existing:
        path.unlink()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def make_json_safe(value: Any) -> Any:
    """Chuyen object/numpy scalar thanh kieu JSON serializable."""
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def write_reports(
    *,
    paths: dict[str, Path],
    metric_row: dict[str, Any],
    per_label: pd.DataFrame,
    training_summary: pd.DataFrame,
    fold_index: int,
    holdout_source: str,
    source_slug: str,
    feature_columns: list[str],
    classifier: HistGradientBoostingClassifier,
    fold_row: pd.Series,
    y_train: np.ndarray,
    coverage: pd.DataFrame,
) -> None:
    """Ghi CSV va metadata JSON cho mot fold."""
    pd.DataFrame([metric_row], columns=METRICS_COLUMNS).to_csv(
        paths["metrics"], index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        [
            {
                "fold_index": fold_index,
                "holdout_source": holdout_source,
                "TN": metric_row["TN"],
                "FP": metric_row["FP"],
                "FN": metric_row["FN"],
                "TP": metric_row["TP"],
                "holdout_rows": metric_row["holdout_rows"],
            }
        ]
    ).to_csv(paths["confusion_matrix"], index=False, encoding="utf-8-sig")
    per_label.to_csv(paths["per_label_metrics"], index=False, encoding="utf-8-sig")
    training_summary.to_csv(paths["training_summary"], index=False, encoding="utf-8-sig")

    unseen = coverage[
        (coverage["holdout_source"] == holdout_source)
        & (coverage["coverage_type"] == "unseen_attack")
    ]
    metadata = {
        "fold_index": fold_index,
        "holdout_source": holdout_source,
        "source_slug": source_slug,
        "threshold": THRESHOLD,
        "feature_columns": feature_columns,
        "train_sample_size": TRAIN_SAMPLE_SIZE,
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "model_parameters": make_json_safe(classifier.get_params()),
        "n_iter_": int(getattr(classifier, "n_iter_", 0)),
        "remaining_train_counts": {
            "rows": require_int(fold_row["remaining_train_rows"], "remaining_train_rows"),
            "benign_rows": require_int(fold_row["remaining_benign_rows"], "remaining_benign_rows"),
            "attack_rows": require_int(fold_row["remaining_attack_rows"], "remaining_attack_rows"),
        },
        "sampled_train_counts": {
            "rows": int(len(y_train)),
            "benign_rows": int(np.sum(y_train == 0)),
            "attack_rows": int(np.sum(y_train == 1)),
        },
        "holdout_counts": {
            "rows": require_int(fold_row["holdout_rows"], "holdout_rows"),
            "benign_rows": require_int(fold_row["holdout_benign_rows"], "holdout_benign_rows"),
            "attack_rows": require_int(fold_row["holdout_attack_rows"], "holdout_attack_rows"),
        },
        "expected_unseen_attack_labels": [
            {
                "Label": str(row["Label"]),
                "rows": require_int(row["holdout_rows"], f"unseen rows {row['Label']}"),
            }
            for _, row in unseen.iterrows()
        ],
        "output_file_names": {name: path.name for name, path in paths.items()},
        "created_at": datetime.now(timezone.utc).isoformat(),
        "validation_used": False,
        "test_used": False,
        "holdout_used_for_training": False,
        "holdout_used_for_early_stopping": False,
        "holdout_used_for_threshold_selection": False,
    }
    paths["metadata"].write_text(
        json.dumps(make_json_safe(metadata), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def validate_written_reports(paths: dict[str, Path], metric_row: dict[str, Any]) -> None:
    """Doc lai output va kiem tra truong chinh sau khi ghi."""
    metrics = pd.read_csv(paths["metrics"])
    require_columns(metrics, paths["metrics"], METRICS_COLUMNS)
    if len(metrics) != 1:
        raise ValueError("Metrics CSV sau khi ghi phai co dung 1 dong.")
    if int(metrics.iloc[0]["holdout_rows"]) != int(metric_row["holdout_rows"]):
        raise ValueError("Metrics CSV doc lai khong khop holdout_rows.")
    metrics_threshold = require_float(metrics.iloc[0]["threshold"], "metrics threshold")
    if not math.isclose(metrics_threshold, THRESHOLD, abs_tol=1e-12):
        raise ValueError(f"Threshold trong metrics CSV phai bang {THRESHOLD}.")

    confusion = pd.read_csv(paths["confusion_matrix"])
    require_columns(confusion, paths["confusion_matrix"], ["TN", "FP", "FN", "TP", "holdout_rows"])
    if int(confusion.iloc[0]["TN"]) != int(metric_row["TN"]):
        raise ValueError("Confusion matrix doc lai khong khop TN.")

    per_label = pd.read_csv(paths["per_label_metrics"])
    if int(per_label["rows"].sum()) != int(metric_row["holdout_rows"]):
        raise ValueError("Per-label CSV doc lai khong khop holdout_rows.")

    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    required_keys = [
        "fold_index",
        "holdout_source",
        "feature_columns",
        "threshold",
        "validation_used",
        "test_used",
        "holdout_used_for_training",
        "holdout_used_for_early_stopping",
        "holdout_used_for_threshold_selection",
    ]
    for key in required_keys:
        if key not in metadata:
            raise ValueError(f"Metadata sau khi ghi thieu key {key}.")

    false_flags = [
        "holdout_used_for_training",
        "holdout_used_for_early_stopping",
        "holdout_used_for_threshold_selection",
        "validation_used",
        "test_used",
    ]
    for flag in false_flags:
        if metadata[flag] is not False:
            raise ValueError(f"Metadata flag {flag} phai bang false.")

    metadata_threshold = require_float(metadata["threshold"], "metadata threshold")
    if not math.isclose(metadata_threshold, THRESHOLD, abs_tol=1e-12):
        raise ValueError(f"Threshold trong metadata phai bang {THRESHOLD}.")


def validate_train_sample_labels(
    y_train: np.ndarray,
    binary_labels: np.ndarray,
    sampled_indices: np.ndarray,
) -> None:
    """Doi chieu BinaryLabel feature pass voi metadata pass theo global index."""
    expected = binary_labels[sampled_indices]
    if not np.array_equal(y_train, expected):
        mismatch_positions = np.flatnonzero(y_train != expected)
        first = int(mismatch_positions[0]) if len(mismatch_positions) else -1
        global_index = int(sampled_indices[first]) if first >= 0 else -1
        raise ValueError(
            "BinaryLabel giua metadata pass va feature pass khong khop theo "
            "sampled global indices. "
            f"First mismatch sample_position={first}, global_index={global_index}."
        )


def validate_holdout_arrays(
    *,
    y_holdout: np.ndarray,
    holdout_label_codes: np.ndarray,
    fold_row: pd.Series,
    code_to_label: dict[int, str],
    label_to_binary: dict[str, int],
) -> None:
    """Kiem tra y_holdout va Label trong holdout khop fold plan."""
    if len(y_holdout) != require_int(fold_row["holdout_rows"], "holdout_rows"):
        raise ValueError("y_holdout row count khong khop fold plan.")
    if int(np.sum(y_holdout == 0)) != require_int(fold_row["holdout_benign_rows"], "holdout_benign_rows"):
        raise ValueError("holdout benign count khong khop fold plan.")
    if int(np.sum(y_holdout == 1)) != require_int(fold_row["holdout_attack_rows"], "holdout_attack_rows"):
        raise ValueError("holdout attack count khong khop fold plan.")
    for label_code in np.unique(holdout_label_codes):
        label = code_to_label[int(label_code)]
        expected_binary = label_to_binary[label]
        mask = holdout_label_codes == label_code
        if not np.all(y_holdout[mask] == expected_binary):
            raise ValueError(f"Label {label!r} khong khop BinaryLabel trong holdout.")


def evaluate_holdout(
    pipeline: Pipeline,
    x_holdout: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Predict probability va threshold 0.5 tren holdout."""
    inference_start = time.perf_counter()
    probability_attack = get_attack_probability(pipeline, x_holdout)
    y_pred = (probability_attack >= THRESHOLD).astype(np.int8)
    inference_seconds = time.perf_counter() - inference_start
    return probability_attack, y_pred, inference_seconds


def print_results(
    *,
    fold_index: int,
    holdout_source: str,
    training_summary: pd.DataFrame,
    metric_row: dict[str, Any],
    per_label: pd.DataFrame,
) -> None:
    """In tom tat sau khi chay mot fold."""
    print(f"\nFold index: {fold_index}")
    print(f"Holdout source: {holdout_source}")
    print("\nDistribution:")
    print(training_summary.to_string(index=False))
    print(f"\nn_iter_: {metric_row['n_iter']}")
    print(
        "Timing seconds: "
        f"metadata={metric_row['metadata_pass_seconds']:.3f}, "
        f"feature_fill={metric_row['feature_fill_seconds']:.3f}, "
        f"training={metric_row['training_seconds']:.3f}, "
        f"inference={metric_row['inference_seconds']:.3f}"
    )
    print("\nConfusion matrix:")
    print(pd.DataFrame([{key: metric_row[key] for key in ["TN", "FP", "FN", "TP"]}]).to_string(index=False))
    short_metrics = [
        "accuracy",
        "precision_attack",
        "recall_attack",
        "f1_attack",
        "specificity",
        "false_positive_rate",
        "matthews_corrcoef",
    ]
    print("\nMetrics:")
    print(pd.DataFrame([{key: metric_row[key] for key in short_metrics}]).to_string(index=False))
    print("\nPer-label detection:")
    print(
        per_label[
            [
                "Label",
                "BinaryLabel",
                "coverage_type",
                "rows",
                "attack_detection_rate",
                "benign_false_positive_rate",
            ]
        ].to_string(index=False)
    )


def run_fold(args: argparse.Namespace) -> None:
    """Chay mot fold source-holdout."""
    validate_hgb_signature()
    feature_columns = read_feature_columns()
    split_summary, source_summary, label_distribution, coverage, fold_plan = read_reports()
    expected_train_rows = validate_source_reports(
        split_summary, source_summary, label_distribution, fold_plan
    )
    fold_row = select_fold(fold_plan, int(args.fold_index))
    fold_index = int(args.fold_index)
    holdout_source = str(fold_row["holdout_source"])
    source_slug = safe_slug(holdout_source)
    paths = output_paths(fold_index, holdout_source)
    prepare_outputs(paths, bool(args.overwrite))

    parts = find_train_parts()
    metadata_rows, row_counts = inspect_parquet_metadata(parts, feature_columns)
    source_to_code = build_source_mapping(source_summary)
    label_to_code, code_to_label, label_to_binary = build_label_mapping(label_distribution)
    source_codes, binary_labels, source_counter, metadata_pass_seconds = metadata_pass(
        parts,
        row_counts,
        source_to_code,
    )
    validate_metadata_counts(
        metadata_rows=metadata_rows,
        expected_train_rows=expected_train_rows,
        source_counter=source_counter,
        source_summary=source_summary,
    )

    holdout_code = source_code_for_holdout(source_to_code, holdout_source)
    sampled_indices, holdout_indices, remaining_indices = select_sample_indices(
        source_codes=source_codes,
        binary_labels=binary_labels,
        holdout_code=holdout_code,
        fold_row=fold_row,
    )
    if len(remaining_indices) + len(holdout_indices) != expected_train_rows:
        raise ValueError("Remaining + holdout khong bang tong train.")
    if int(np.sum(binary_labels[remaining_indices] == 0)) != require_int(
        fold_row["remaining_benign_rows"], "remaining_benign_rows"
    ):
        raise ValueError("Remaining benign count khong khop fold plan.")
    if int(np.sum(binary_labels[remaining_indices] == 1)) != require_int(
        fold_row["remaining_attack_rows"], "remaining_attack_rows"
    ):
        raise ValueError("Remaining attack count khong khop fold plan.")

    (
        x_train,
        y_train,
        x_holdout,
        y_holdout,
        holdout_label_codes,
        feature_fill_seconds,
    ) = fill_feature_arrays(
        parts=parts,
        row_counts=row_counts,
        feature_columns=feature_columns,
        sampled_indices=sampled_indices,
        holdout_source=holdout_source,
        expected_holdout_rows=require_int(fold_row["holdout_rows"], "holdout_rows"),
        label_to_code=label_to_code,
    )
    validate_train_sample_labels(
        y_train=y_train,
        binary_labels=binary_labels,
        sampled_indices=sampled_indices,
    )
    validate_holdout_arrays(
        y_holdout=y_holdout,
        holdout_label_codes=holdout_label_codes,
        fold_row=fold_row,
        code_to_label=code_to_label,
        label_to_binary=label_to_binary,
    )

    pipeline = make_pipeline()
    print("\nFitting HGB source-holdout fold...")
    training_seconds = fit_pipeline(pipeline, x_train, y_train)
    classifier = pipeline.named_steps["classifier"]
    n_iter = int(getattr(classifier, "n_iter_", 0))

    evaluation_start = time.perf_counter()
    probability_attack, y_pred, inference_seconds = evaluate_holdout(
        pipeline,
        x_holdout,
    )
    supports_binary_metrics = bool(fold_row["supports_binary_metrics"])
    metric_row = compute_metrics(
        y_true=y_holdout,
        y_pred=y_pred,
        probability_attack=probability_attack,
        supports_binary_metrics=supports_binary_metrics,
        fold_row=fold_row,
        fold_index=fold_index,
        metadata_pass_seconds=metadata_pass_seconds,
        feature_fill_seconds=feature_fill_seconds,
        training_seconds=training_seconds,
        inference_seconds=inference_seconds,
        n_iter=n_iter,
    )

    training_summary = build_training_summary(
        fold_index=fold_index,
        holdout_source=holdout_source,
        fold_row=fold_row,
        y_train=y_train,
    )
    per_label = build_per_label_metrics(
        fold_index=fold_index,
        holdout_source=holdout_source,
        y_true=y_holdout,
        y_pred=y_pred,
        holdout_label_codes=holdout_label_codes,
        code_to_label=code_to_label,
        label_to_binary=label_to_binary,
        coverage=coverage,
    )
    validate_metric_row(metric_row, fold_row)
    validate_per_label(
        per_label,
        metric_row,
        fold_row,
        label_distribution,
        holdout_source,
    )
    metric_row["holdout_total_evaluation_seconds"] = time.perf_counter() - evaluation_start
    validate_evaluation_timing(metric_row)

    write_reports(
        paths=paths,
        metric_row=metric_row,
        per_label=per_label,
        training_summary=training_summary,
        fold_index=fold_index,
        holdout_source=holdout_source,
        source_slug=source_slug,
        feature_columns=feature_columns,
        classifier=classifier,
        fold_row=fold_row,
        y_train=y_train,
        coverage=coverage,
    )
    validate_written_reports(paths, metric_row)
    print_results(
        fold_index=fold_index,
        holdout_source=holdout_source,
        training_summary=training_summary,
        metric_row=metric_row,
        per_label=per_label,
    )
    print("\nWrote:")
    for path in paths.values():
        print(f"- {path}")


def main() -> None:
    """Entry point."""
    args = parse_args()
    _, _, _, _, fold_plan = read_reports()
    if args.list_folds:
        list_folds(fold_plan)
        return
    run_fold(args)


if __name__ == "__main__":
    main()

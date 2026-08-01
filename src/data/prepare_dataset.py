from __future__ import annotations

import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "CICIDS2017"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "CICIDS2017_clean"
REPORT_DIR = PROJECT_ROOT / "reports"

EXPECTED_CSV_COUNT = 8
CHUNK_SIZE = 100_000
LABEL_COLUMN = "Label"
BINARY_LABEL_COLUMN = "BinaryLabel"
SOURCE_FILE_COLUMN = "SourceFile"
PARQUET_COMPRESSION = "snappy"

WEB_ATTACK_LABELS = {
    "Web Attack \ufffd Brute Force": "Web Attack - Brute Force",
    "Web Attack \ufffd XSS": "Web Attack - XSS",
    "Web Attack \ufffd Sql Injection": "Web Attack - Sql Injection",
}

NEGATIVE_CHECK_COLUMNS = [
    "Flow Duration",
    "Flow IAT Min",
    "Flow Bytes/s",
    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",
]

FWD_HEADER_COLUMN = "Fwd Header Length"
FWD_HEADER_DUPLICATE_COLUMN = "Fwd Header Length.1"


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa tên cột bằng cách xóa khoảng trắng ở đầu và cuối."""
    df.columns = df.columns.str.strip()
    return df


def normalize_labels(labels: pd.Series) -> pd.Series:
    """Chuẩn hóa nhãn CICIDS2017 nhưng vẫn giữ ý nghĩa đa lớp."""
    cleaned = labels.astype(str).str.strip()
    return cleaned.replace(WEB_ATTACK_LABELS)


def make_binary_labels(labels: pd.Series) -> pd.Series:
    """BENIGN là 0, mọi nhãn tấn công là 1."""
    return (labels != "BENIGN").astype("int8")


def find_csv_files() -> list[Path]:
    """Tìm và kiểm tra đủ 8 file CSV CICIDS2017."""
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {RAW_DATA_DIR}")

    csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))
    if len(csv_files) != EXPECTED_CSV_COUNT:
        raise FileNotFoundError(
            "CICIDS2017 cần đúng "
            f"{EXPECTED_CSV_COUNT} file CSV trong {RAW_DATA_DIR}, "
            f"nhưng tìm thấy {len(csv_files)} file."
        )

    return csv_files


def read_csv_chunks(csv_path: Path) -> Iterable[pd.DataFrame]:
    """Đọc CSV theo chunk để tránh nạp toàn bộ dataset vào RAM."""
    try:
        reader = pd.read_csv(csv_path, chunksize=CHUNK_SIZE, low_memory=False)
        yield from reader
    except UnicodeDecodeError:
        reader = pd.read_csv(
            csv_path,
            chunksize=CHUNK_SIZE,
            encoding="latin-1",
            low_memory=False,
        )
        yield from reader


def validate_headers(csv_files: list[Path]) -> list[str]:
    """Kiểm tra các file có cùng schema sau khi strip tên cột."""
    reference_columns: list[str] | None = None

    for csv_path in csv_files:
        header = pd.read_csv(csv_path, nrows=0)
        columns = [column.strip() for column in header.columns]
        duplicate_columns = [
            column for column, count in Counter(columns).items() if count > 1
        ]

        if duplicate_columns:
            raise ValueError(
                f"{csv_path.name} có cột trùng sau khi strip: {duplicate_columns}"
            )

        if LABEL_COLUMN not in columns:
            raise ValueError(f"{csv_path.name} thiếu cột bắt buộc: {LABEL_COLUMN}")

        missing_negative_columns = [
            column for column in NEGATIVE_CHECK_COLUMNS if column not in columns
        ]
        if missing_negative_columns:
            raise ValueError(
                f"{csv_path.name} thiếu cột kiểm tra giá trị âm: "
                f"{missing_negative_columns}"
            )

        if reference_columns is None:
            reference_columns = columns
        elif columns != reference_columns:
            raise ValueError(
                f"{csv_path.name} có thứ tự hoặc danh sách cột khác file đầu tiên."
            )

    if reference_columns is None:
        raise RuntimeError("Không đọc được header từ file CSV nào.")

    return reference_columns


def add_labels_and_source(df: pd.DataFrame, csv_path: Path) -> pd.DataFrame:
    """Thêm nhãn nhị phân và metadata nguồn file."""
    df = normalize_columns(df)
    if df[LABEL_COLUMN].isna().any():
        missing_count = int(df[LABEL_COLUMN].isna().sum())
        raise ValueError(
            f"{csv_path.name} có {missing_count:,} dòng Label bị NaN. "
            "Không được chuyển Label NaN thành chuỗi 'nan'."
        )
    df[LABEL_COLUMN] = normalize_labels(df[LABEL_COLUMN])
    df[BINARY_LABEL_COLUMN] = make_binary_labels(df[LABEL_COLUMN])
    df[SOURCE_FILE_COLUMN] = csv_path.name
    return df

def get_feature_columns(columns: list[str], drop_columns: set[str]) -> list[str]:
    """Lấy danh sách feature dùng cho ML, không gồm Label hoặc SourceFile."""
    return [
        column
        for column in columns
        if column not in drop_columns
        and column not in {LABEL_COLUMN, BINARY_LABEL_COLUMN, SOURCE_FILE_COLUMN}
    ]


def ensure_numeric_features(df: pd.DataFrame, feature_columns: list[str]) -> None:
    """Báo lỗi nếu feature không phải dạng số."""
    non_numeric = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(df[column])
    ]
    if non_numeric:
        raise TypeError(f"Có feature không phải numeric: {non_numeric}")


def invalid_mask(df: pd.DataFrame, feature_columns: list[str]) -> pd.Series:
    """Đánh dấu dòng có NaN hoặc +/-inf trong feature."""
    features = df[feature_columns]
    missing_mask = features.isna().any(axis=1)
    infinite_mask = np.isinf(features.select_dtypes(include=[np.number])).any(axis=1)
    return missing_mask | infinite_mask


def suspicious_negative_mask(df: pd.DataFrame) -> pd.Series:
    """Đánh dấu giá trị âm bất thường theo danh sách cột nghiệp vụ."""
    return (df[NEGATIVE_CHECK_COLUMNS] < 0).any(axis=1)


def update_label_counter(counter: Counter[str], labels: pd.Series) -> None:
    """Cộng dồn phân bố nhãn."""
    counter.update(labels.value_counts().to_dict())


def update_removed_counter(
    counter: Counter[tuple[str, str]],
    reason: str,
    labels: pd.Series,
) -> None:
    """Cộng dồn số dòng bị loại theo lý do và nhãn."""
    for label, count in labels.value_counts().items():
        counter[(reason, str(label))] += int(count)


def first_pass_profile(
    csv_files: list[Path],
    columns: list[str],
) -> tuple[dict[str, object], set[str], Counter[str], Counter[tuple[str, str]]]:
    """Lượt 1: thống kê invalid, giá trị âm, cột hằng và cột trùng."""
    base_feature_columns = get_feature_columns(columns, drop_columns=set())
    label_before: Counter[str] = Counter()
    removed_by_reason: Counter[tuple[str, str]] = Counter()
    min_by_column: dict[str, float] = {}
    max_by_column: dict[str, float] = {}
    fwd_header_equal = True
    rows_raw = 0
    rows_after_invalid = 0
    rows_after_negative = 0

    for csv_path in csv_files:
        for chunk in read_csv_chunks(csv_path):
            df = add_labels_and_source(chunk, csv_path)
            ensure_numeric_features(df, base_feature_columns)

            rows_raw += len(df)
            update_label_counter(label_before, df[LABEL_COLUMN])

            bad_invalid = invalid_mask(df, base_feature_columns)
            update_removed_counter(
                removed_by_reason,
                "nan_or_infinite",
                df.loc[bad_invalid, LABEL_COLUMN],
            )

            valid_df = df.loc[~bad_invalid].copy()
            rows_after_invalid += len(valid_df)

            bad_negative = suspicious_negative_mask(valid_df)
            update_removed_counter(
                removed_by_reason,
                "suspicious_negative",
                valid_df.loc[bad_negative, LABEL_COLUMN],
            )

            clean_df = valid_df.loc[~bad_negative]
            rows_after_negative += len(clean_df)

            for column in base_feature_columns:
                series = clean_df[column]
                if series.empty:
                    continue
                column_min = series.min()
                column_max = series.max()
                min_by_column[column] = (
                    float(column_min)
                    if column not in min_by_column
                    else min(min_by_column[column], float(column_min))
                )
                max_by_column[column] = (
                    float(column_max)
                    if column not in max_by_column
                    else max(max_by_column[column], float(column_max))
                )

            if (
                FWD_HEADER_COLUMN in clean_df.columns
                and FWD_HEADER_DUPLICATE_COLUMN in clean_df.columns
            ):
                fwd_header_equal = fwd_header_equal and bool(
                    (
                        clean_df[FWD_HEADER_COLUMN]
                        == clean_df[FWD_HEADER_DUPLICATE_COLUMN]
                    ).all()
                )
            else:
                fwd_header_equal = False

    constant_zero_columns = {
        column
        for column in base_feature_columns
        if min_by_column.get(column) == 0.0 and max_by_column.get(column) == 0.0
    }

    drop_columns = set(constant_zero_columns)
    if fwd_header_equal:
        drop_columns.add(FWD_HEADER_DUPLICATE_COLUMN)

    summary = {
        "rows_raw": rows_raw,
        "rows_after_invalid": rows_after_invalid,
        "rows_after_negative": rows_after_negative,
        "removed_nan_or_infinite": rows_raw - rows_after_invalid,
        "removed_suspicious_negative": rows_after_invalid - rows_after_negative,
        "constant_zero_columns": sorted(constant_zero_columns),
        "fwd_header_duplicate_equal": fwd_header_equal,
        "drop_columns": sorted(drop_columns),
    }
    return summary, drop_columns, label_before, removed_by_reason


def hash_features(df: pd.DataFrame, feature_columns: list[str]) -> pd.Series:
    """Tạo hash ổn định cho vector feature."""
    return pd.util.hash_pandas_object(
        df[feature_columns],
        index=False,
        categorize=True,
    ).astype("uint64")


def hash_exact_binary_rows(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.Series:
    """Tạo hash cho exact duplicate: toàn bộ feature + BinaryLabel."""
    exact_columns = feature_columns + [BINARY_LABEL_COLUMN]
    return pd.util.hash_pandas_object(
        df[exact_columns],
        index=False,
        categorize=True,
    ).astype("uint64")


def filter_invalid_and_negative(
    df: pd.DataFrame,
    feature_columns_before_drop: list[str],
) -> pd.DataFrame:
    """Áp dụng đúng thứ tự loại invalid rồi loại giá trị âm bất thường."""
    bad_invalid = invalid_mask(df, feature_columns_before_drop)
    valid_df = df.loc[~bad_invalid].copy()
    bad_negative = suspicious_negative_mask(valid_df)
    return valid_df.loc[~bad_negative].copy()


def second_pass_find_conflicts(
    csv_files: list[Path],
    columns: list[str],
    drop_columns: set[str],
) -> set[int]:
    """Lượt 2: tìm feature vector có cả BinaryLabel 0 và 1 trên toàn cục."""
    feature_columns_before_drop = get_feature_columns(columns, drop_columns=set())
    feature_columns = get_feature_columns(columns, drop_columns=drop_columns)
    label_masks: dict[int, int] = {}

    for csv_path in csv_files:
        for chunk in read_csv_chunks(csv_path):
            df = add_labels_and_source(chunk, csv_path)
            df = filter_invalid_and_negative(df, feature_columns_before_drop)
            df = df.drop(columns=list(drop_columns), errors="ignore")

            feature_hashes = hash_features(df, feature_columns)
            pairs = pd.DataFrame(
                {
                    "feature_hash": feature_hashes.to_numpy(),
                    BINARY_LABEL_COLUMN: df[BINARY_LABEL_COLUMN].to_numpy(),
                }
            ).drop_duplicates()

            for feature_hash, binary_label in zip(
                pairs["feature_hash"].tolist(),
                pairs[BINARY_LABEL_COLUMN].tolist(),
            ):
                feature_key = int(feature_hash)
                label_masks[feature_key] = label_masks.get(feature_key, 0) | (
                    1 << int(binary_label)
                )

    conflict_hashes = {
        feature_hash for feature_hash, mask in label_masks.items() if mask == 0b11
    }

    print(f"Vector conflict nhị phân: {len(conflict_hashes):,}")
    return conflict_hashes


def count_conflict_rows(
    removed_by_reason: Counter[tuple[str, str]],
    labels: pd.Series,
) -> int:
    """Thống kê dòng conflict theo Label và trả về tổng số dòng conflict."""
    conflict_rows = int(len(labels))
    update_removed_counter(
        removed_by_reason,
        "binary_label_conflict",
        labels,
    )
    return conflict_rows

def reset_processed_dir() -> None:
    """Làm sạch thư mục output đã xử lý, không đụng dữ liệu raw."""
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def third_pass_write_clean_data(
    csv_files: list[Path],
    columns: list[str],
    drop_columns: set[str],
    conflict_hashes: set[int],
) -> tuple[int, int, int, Counter[str], Counter[tuple[str, str]]]:
    """Lượt 3: bỏ conflict, bỏ exact duplicate và ghi Parquet theo part."""
    reset_processed_dir()

    feature_columns_before_drop = get_feature_columns(columns, drop_columns=set())
    feature_columns = get_feature_columns(columns, drop_columns=drop_columns)
    output_columns = feature_columns + [
        LABEL_COLUMN,
        BINARY_LABEL_COLUMN,
        SOURCE_FILE_COLUMN,
    ]

    seen_exact_hashes: set[int] = set()
    final_label_counts: Counter[str] = Counter()
    removed_by_reason: Counter[tuple[str, str]] = Counter()
    rows_after_conflict = 0
    conflict_rows = 0
    final_rows = 0
    part_index = 0

    for csv_path in csv_files:
        for chunk in read_csv_chunks(csv_path):
            df = add_labels_and_source(chunk, csv_path)
            df = filter_invalid_and_negative(df, feature_columns_before_drop)
            df = df.drop(columns=list(drop_columns), errors="ignore")

            feature_hashes = hash_features(df, feature_columns)
            conflict_mask = feature_hashes.isin(conflict_hashes)
            conflict_rows += count_conflict_rows(
                removed_by_reason,
                df.loc[conflict_mask, LABEL_COLUMN],
            )
            kept_after_conflict = df.loc[~conflict_mask].copy()
            rows_after_conflict += len(kept_after_conflict)

            exact_hashes = hash_exact_binary_rows(
                kept_after_conflict,
                feature_columns,
            )
            keep_mask_values: list[bool] = []
            duplicate_mask_values: list[bool] = []

            for exact_hash in exact_hashes.tolist():
                exact_key = int(exact_hash)
                if exact_key in seen_exact_hashes:
                    keep_mask_values.append(False)
                    duplicate_mask_values.append(True)
                else:
                    seen_exact_hashes.add(exact_key)
                    keep_mask_values.append(True)
                    duplicate_mask_values.append(False)

            keep_mask = pd.Series(keep_mask_values, index=kept_after_conflict.index)
            duplicate_mask = pd.Series(
                duplicate_mask_values,
                index=kept_after_conflict.index,
            )

            update_removed_counter(
                removed_by_reason,
                "exact_duplicate_binary",
                kept_after_conflict.loc[duplicate_mask, LABEL_COLUMN],
            )

            output_df = kept_after_conflict.loc[keep_mask, output_columns]
            if output_df.empty:
                continue

            update_label_counter(final_label_counts, output_df[LABEL_COLUMN])
            final_rows += len(output_df)

            output_path = PROCESSED_DIR / f"part-{part_index:05d}.parquet"
            output_df.to_parquet(
                output_path,
                index=False,
                compression=PARQUET_COMPRESSION,
                engine="pyarrow",
            )
            part_index += 1

    return (
        rows_after_conflict,
        conflict_rows,
        final_rows,
        final_label_counts,
        removed_by_reason,
    )


def write_cleaning_summary(
    summary: dict[str, object],
    conflict_rows: int,
    conflict_vector_count: int,
    rows_after_conflict: int,
    final_rows: int,
) -> None:
    """Ghi báo cáo tổng quan quá trình làm sạch."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        ("rows_raw", summary["rows_raw"]),
        ("rows_after_nan_or_infinite", summary["rows_after_invalid"]),
        ("rows_after_suspicious_negative", summary["rows_after_negative"]),
        ("rows_after_binary_label_conflict", rows_after_conflict),
        ("rows_final_after_exact_duplicate", final_rows),
        ("removed_nan_or_infinite", summary["removed_nan_or_infinite"]),
        ("removed_suspicious_negative", summary["removed_suspicious_negative"]),
        ("removed_binary_label_conflict", conflict_rows),
        (
            "removed_exact_duplicate_binary",
            rows_after_conflict - final_rows,
        ),
        ("binary_conflict_vector_count", conflict_vector_count),
        ("fwd_header_duplicate_equal", summary["fwd_header_duplicate_equal"]),
        ("dropped_columns", "|".join(summary["drop_columns"])),
    ]
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(
        REPORT_DIR / "dataset_cleaning_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )


def write_label_distribution(
    label_before: Counter[str],
    label_after: Counter[str],
) -> None:
    """Ghi phân bố nhãn trước và sau làm sạch."""
    rows: list[dict[str, object]] = []
    for stage, counts in [
        ("before", label_before),
        ("after", label_after),
    ]:
        for label, count in sorted(counts.items()):
            rows.append(
                {
                    "stage": stage,
                    "Label": label,
                    "BinaryLabel": 0 if label == "BENIGN" else 1,
                    "rows": int(count),
                }
            )

    pd.DataFrame(rows).to_csv(
        REPORT_DIR / "label_distribution_before_after.csv",
        index=False,
        encoding="utf-8-sig",
    )


def write_removed_rows_report(
    removed_by_reason: Counter[tuple[str, str]],
) -> None:
    """Ghi số dòng bị loại theo lý do và nhãn."""
    rows = [
        {
            "reason": reason,
            "Label": label,
            "BinaryLabel": 0 if label == "BENIGN" else 1,
            "rows": int(count),
        }
        for (reason, label), count in sorted(removed_by_reason.items())
    ]
    pd.DataFrame(rows).to_csv(
        REPORT_DIR / "removed_rows_by_reason.csv",
        index=False,
        encoding="utf-8-sig",
    )


def write_feature_columns(feature_columns: list[str]) -> None:
    """Ghi danh sách feature cuối cùng, không gồm Label/BinaryLabel/SourceFile."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORT_DIR / "final_feature_columns.txt"
    output_path.write_text("\n".join(feature_columns) + "\n", encoding="utf-8")


def validate_clean_dataset(feature_columns: list[str]) -> None:
    """Kiểm tra điều kiện cuối cùng sau khi ghi dữ liệu sạch."""
    parquet_files = sorted(PROCESSED_DIR.glob("*.parquet"))
    if not parquet_files:
        raise RuntimeError(f"Không tìm thấy file Parquet trong {PROCESSED_DIR}")

    seen_exact_hashes: set[int] = set()
    feature_label_masks: dict[int, int] = defaultdict(int)
    binary_values: set[int] = set()
    final_binary_counts: Counter[int] = Counter()
    final_rows = 0

    for parquet_path in parquet_files:
        df = pd.read_parquet(parquet_path, engine="pyarrow")
        final_rows += len(df)

        required_columns = set(feature_columns) | {
            LABEL_COLUMN,
            BINARY_LABEL_COLUMN,
            SOURCE_FILE_COLUMN,
        }
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(
                f"{parquet_path.name} thiếu cột sau xử lý: {sorted(missing_columns)}"
            )

        if df[feature_columns].isna().any().any():
            raise ValueError(f"{parquet_path.name} vẫn còn NaN.")

        if np.isinf(df[feature_columns].select_dtypes(include=[np.number])).any().any():
            raise ValueError(f"{parquet_path.name} vẫn còn +/-inf.")

        current_binary_values = set(df[BINARY_LABEL_COLUMN].unique().tolist())
        binary_values.update(int(value) for value in current_binary_values)
        if not current_binary_values.issubset({0, 1}):
            raise ValueError(
                f"{parquet_path.name} có BinaryLabel ngoài 0/1: "
                f"{sorted(current_binary_values)}"
            )

        exact_hashes = hash_exact_binary_rows(df, feature_columns)
        for exact_hash in exact_hashes.tolist():
            exact_key = int(exact_hash)
            if exact_key in seen_exact_hashes:
                raise ValueError("Dataset cuối vẫn còn exact duplicate toàn cục.")
            seen_exact_hashes.add(exact_key)

        feature_hashes = hash_features(df, feature_columns)
        for feature_hash, binary_label in zip(
            feature_hashes.tolist(),
            df[BINARY_LABEL_COLUMN].tolist(),
        ):
            feature_label_masks[int(feature_hash)] |= 1 << int(binary_label)

        final_binary_counts.update(df[BINARY_LABEL_COLUMN].value_counts().to_dict())

    conflict_count = sum(1 for mask in feature_label_masks.values() if mask == 0b11)
    if conflict_count:
        raise ValueError(
            "Dataset cuối vẫn còn feature vector có cả BinaryLabel 0 và 1: "
            f"{conflict_count:,} vector."
        )

    if binary_values != {0, 1}:
        raise ValueError(
            f"Dataset cuối cần có cả BinaryLabel 0 và 1, hiện có: {sorted(binary_values)}"
        )

    print("\nKIỂM TRA CUỐI")
    print(f"Tổng dòng sạch: {final_rows:,}")
    print(f"BENIGN cuối: {final_binary_counts[0]:,}")
    print(f"ATTACK cuối: {final_binary_counts[1]:,}")
    print("Không còn NaN, +/-inf, exact duplicate hoặc conflict nhị phân.")


def main() -> None:
    """Chạy pipeline làm sạch toàn cục cho CICIDS2017."""
    csv_files = find_csv_files()
    columns = validate_headers(csv_files)

    print(f"Tìm thấy {len(csv_files)} file CSV.")
    print(f"Thư mục raw: {RAW_DATA_DIR}")

    first_summary, drop_columns, label_before, removed_first_pass = first_pass_profile(
        csv_files,
        columns,
    )
    print("\nSAU LƯỢT 1")
    print(f"Dòng ban đầu: {first_summary['rows_raw']:,}")
    print(f"Sau loại NaN/inf: {first_summary['rows_after_invalid']:,}")
    print(f"Sau loại giá trị âm bất thường: {first_summary['rows_after_negative']:,}")
    print(f"Cột bị loại: {first_summary['drop_columns']}")

    conflict_hashes = second_pass_find_conflicts(
        csv_files,
        columns,
        drop_columns,
    )

    (
        rows_after_conflict,
        conflict_rows,
        final_rows,
        label_after,
        removed_third_pass,
    ) = third_pass_write_clean_data(
        csv_files,
        columns,
        drop_columns,
        conflict_hashes,
    )

    removed_by_reason = Counter()
    removed_by_reason.update(removed_first_pass)
    removed_by_reason.update(removed_third_pass)

    feature_columns = get_feature_columns(columns, drop_columns=drop_columns)
    write_cleaning_summary(
        first_summary,
        conflict_rows,
        len(conflict_hashes),
        rows_after_conflict,
        final_rows,
    )
    write_label_distribution(label_before, label_after)
    write_removed_rows_report(removed_by_reason)
    write_feature_columns(feature_columns)

    print("\nSAU GHI PARQUET")
    print(f"Sau loại conflict: {rows_after_conflict:,}")
    print(f"Sau loại exact duplicate nhị phân: {final_rows:,}")
    print(f"Đã lưu dữ liệu sạch tại: {PROCESSED_DIR}")
    print(f"Đã lưu báo cáo tại: {REPORT_DIR}")

    validate_clean_dataset(feature_columns)


if __name__ == "__main__":
    main()

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "CICIDS2017_clean"
SPLIT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "CICIDS2017_splits"
REPORT_DIR = PROJECT_ROOT / "reports"
FEATURE_COLUMNS_PATH = REPORT_DIR / "final_feature_columns.txt"

LABEL_COLUMN = "Label"
BINARY_LABEL_COLUMN = "BinaryLabel"
SOURCE_FILE_COLUMN = "SourceFile"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42

TRAIN_CODE = np.int8(0)
VALIDATION_CODE = np.int8(1)
TEST_CODE = np.int8(2)
UNASSIGNED_CODE = np.int8(-1)

SPLIT_NAMES = {
    int(TRAIN_CODE): "train",
    int(VALIDATION_CODE): "validation",
    int(TEST_CODE): "test",
}
PARQUET_COMPRESSION = "snappy"
EXPECTED_FEATURE_COUNT = 69
RATIO_TOLERANCE = 0.002
ATTACK_RATE_TOLERANCE = 0.001


def find_clean_parquet_files() -> list[Path]:
    """Tìm các part Parquet của dataset đã làm sạch."""
    parquet_files = sorted(CLEAN_DATA_DIR.glob("part-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"Không tìm thấy part-*.parquet trong {CLEAN_DATA_DIR}")
    return parquet_files


def read_feature_columns() -> list[str]:
    """Đọc danh sách feature cuối cùng do bước prepare_dataset tạo."""
    if not FEATURE_COLUMNS_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {FEATURE_COLUMNS_PATH}")

    feature_columns = [
        line.strip()
        for line in FEATURE_COLUMNS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(feature_columns) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Cần đúng {EXPECTED_FEATURE_COUNT} feature, "
            f"nhưng đọc được {len(feature_columns)} feature."
        )
    return feature_columns


def inspect_input_schema(
    parquet_files: list[Path],
    feature_columns: list[str],
) -> tuple[pa.Schema, list[str], list[int], int]:
    """Kiểm tra schema input và lấy số dòng từng part bằng metadata."""
    first_schema = pq.ParquetFile(parquet_files[0]).schema_arrow
    input_columns = first_schema.names
    expected_columns = feature_columns + [
        LABEL_COLUMN,
        BINARY_LABEL_COLUMN,
        SOURCE_FILE_COLUMN,
    ]

    if input_columns != expected_columns:
        raise ValueError(
            "Schema input không khớp danh sách feature + Label/BinaryLabel/SourceFile."
        )

    row_counts: list[int] = []
    total_rows = 0
    for parquet_file in parquet_files:
        parquet = pq.ParquetFile(parquet_file)
        if not parquet.schema_arrow.equals(first_schema, check_metadata=False):
            raise ValueError(f"{parquet_file.name} có schema khác part đầu tiên.")
        rows = parquet.metadata.num_rows
        row_counts.append(rows)
        total_rows += rows

    if total_rows == 0:
        raise ValueError("Dataset sạch không có dòng nào.")

    return first_schema, input_columns, row_counts, total_rows


def load_binary_labels(parquet_files: list[Path], total_rows: int) -> np.ndarray:
    """Lượt 1: chỉ đọc BinaryLabel để tạo mảng nhãn nhỏ cho stratify."""
    binary_labels = np.empty(total_rows, dtype=np.int8)
    offset = 0

    for parquet_file in parquet_files:
        labels = pd.read_parquet(
            parquet_file,
            columns=[BINARY_LABEL_COLUMN],
            engine="pyarrow",
        )[BINARY_LABEL_COLUMN]

        if labels.isna().any():
            raise ValueError(f"{parquet_file.name} có BinaryLabel bị NaN.")

        values = labels.to_numpy(dtype=np.int8, copy=False)
        unique_values = set(np.unique(values).tolist())
        if not unique_values.issubset({0, 1}):
            raise ValueError(
                f"{parquet_file.name} có BinaryLabel ngoài 0/1: {sorted(unique_values)}"
            )

        next_offset = offset + len(values)
        binary_labels[offset:next_offset] = values
        offset = next_offset

    if offset != total_rows:
        raise ValueError(
            f"Số dòng BinaryLabel đọc được ({offset:,}) khác metadata ({total_rows:,})."
        )

    if set(np.unique(binary_labels).tolist()) != {0, 1}:
        raise ValueError("Dataset cần có cả BENIGN và ATTACK trước khi chia.")

    return binary_labels


def create_split_code(binary_labels: np.ndarray) -> np.ndarray:
    """Tạo split_code toàn cục: 0=train, 1=validation, 2=test."""
    total_ratio = TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO
    if not np.isclose(total_ratio, 1.0):
        raise ValueError(f"Tổng tỷ lệ split phải bằng 1.0, hiện là {total_ratio}.")

    row_indices = np.arange(len(binary_labels), dtype=np.int64)
    train_indices, temporary_indices = train_test_split(
        row_indices,
        train_size=TRAIN_RATIO,
        random_state=RANDOM_STATE,
        stratify=binary_labels,
    )

    temporary_labels = binary_labels[temporary_indices]
    validation_share = VALIDATION_RATIO / (VALIDATION_RATIO + TEST_RATIO)
    validation_indices, test_indices = train_test_split(
        temporary_indices,
        train_size=validation_share,
        random_state=RANDOM_STATE,
        stratify=temporary_labels,
    )

    split_code = np.full(len(binary_labels), UNASSIGNED_CODE, dtype=np.int8)
    split_code[train_indices] = TRAIN_CODE
    split_code[validation_indices] = VALIDATION_CODE
    split_code[test_indices] = TEST_CODE

    validate_split_code(split_code)
    return split_code


def validate_split_code(split_code: np.ndarray) -> None:
    """Đảm bảo mỗi global row index được gán đúng một split."""
    if np.any(split_code == UNASSIGNED_CODE):
        missing = int(np.sum(split_code == UNASSIGNED_CODE))
        raise ValueError(f"Có {missing:,} global row index chưa được gán split.")

    valid_codes = {int(TRAIN_CODE), int(VALIDATION_CODE), int(TEST_CODE)}
    observed_codes = set(np.unique(split_code).tolist())
    if observed_codes != valid_codes:
        raise ValueError(f"split_code không đủ 3 split: {sorted(observed_codes)}")

    assigned_rows = sum(int(np.sum(split_code == code)) for code in valid_codes)
    if assigned_rows != len(split_code):
        raise ValueError("Có global row index bị lặp hoặc bị bỏ sót trong split_code.")


def safe_reset_split_dir() -> None:
    """Xóa và tạo lại thư mục split, không đụng thư mục clean/raw."""
    processed_root = (PROJECT_ROOT / "data" / "processed").resolve()
    split_root = SPLIT_DATA_DIR.resolve()
    if processed_root not in split_root.parents:
        raise ValueError(f"Đường dẫn split không nằm trong data/processed: {split_root}")

    if SPLIT_DATA_DIR.exists():
        shutil.rmtree(SPLIT_DATA_DIR)

    for split_name in SPLIT_NAMES.values():
        (SPLIT_DATA_DIR / split_name).mkdir(parents=True, exist_ok=True)


def update_reports(
    split_name: str,
    split_df: pd.DataFrame,
    split_rows: Counter[str],
    split_binary_counts: Counter[tuple[str, int]],
    split_label_counts: Counter[tuple[str, str, int]],
    split_source_counts: Counter[tuple[str, str]],
) -> None:
    """Cộng dồn thống kê report cho một phần dữ liệu split."""
    split_rows[split_name] += len(split_df)

    for binary_label, count in split_df[BINARY_LABEL_COLUMN].value_counts().items():
        split_binary_counts[(split_name, int(binary_label))] += int(count)

    label_group = split_df.groupby([LABEL_COLUMN, BINARY_LABEL_COLUMN]).size()
    for (label, binary_label), count in label_group.items():
        split_label_counts[(split_name, str(label), int(binary_label))] += int(count)

    for source_file, count in split_df[SOURCE_FILE_COLUMN].value_counts().items():
        split_source_counts[(split_name, str(source_file))] += int(count)


def write_split_parts(
    parquet_files: list[Path],
    split_code: np.ndarray,
) -> tuple[
    Counter[str],
    Counter[tuple[str, int]],
    Counter[tuple[str, str, int]],
    Counter[tuple[str, str]],
]:
    """Lượt 2: đọc từng part đầy đủ và ghi sang train/validation/test theo offset."""
    safe_reset_split_dir()

    split_rows: Counter[str] = Counter()
    split_binary_counts: Counter[tuple[str, int]] = Counter()
    split_label_counts: Counter[tuple[str, str, int]] = Counter()
    split_source_counts: Counter[tuple[str, str]] = Counter()

    offset = 0
    for input_part_index, parquet_file in enumerate(parquet_files):
        df = pd.read_parquet(parquet_file, engine="pyarrow")
        part_codes = split_code[offset : offset + len(df)]
        if len(part_codes) != len(df):
            raise ValueError(f"Offset split_code không khớp {parquet_file.name}.")

        for code, split_name in SPLIT_NAMES.items():
            mask = part_codes == code
            if not np.any(mask):
                continue

            split_df = df.loc[mask].copy()
            output_path = (
                SPLIT_DATA_DIR
                / split_name
                / f"{split_name}-from-{parquet_file.stem}-{input_part_index:05d}.parquet"
            )
            split_df.to_parquet(
                output_path,
                index=False,
                compression=PARQUET_COMPRESSION,
                engine="pyarrow",
            )
            update_reports(
                split_name,
                split_df,
                split_rows,
                split_binary_counts,
                split_label_counts,
                split_source_counts,
            )

        offset += len(df)

    if offset != len(split_code):
        raise ValueError(
            f"Tổng dòng đã ghi ({offset:,}) khác split_code ({len(split_code):,})."
        )

    return split_rows, split_binary_counts, split_label_counts, split_source_counts


def write_split_summary(
    total_rows: int,
    split_rows: Counter[str],
    split_binary_counts: Counter[tuple[str, int]],
) -> None:
    """Ghi reports/split_summary.csv."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for split_name in SPLIT_NAMES.values():
        rows_in_split = split_rows[split_name]
        benign_rows = split_binary_counts[(split_name, 0)]
        attack_rows = split_binary_counts[(split_name, 1)]
        rows.append(
            {
                "split": split_name,
                "rows": rows_in_split,
                "percentage": rows_in_split / total_rows * 100,
                "benign_rows": benign_rows,
                "attack_rows": attack_rows,
                "benign_percentage": benign_rows / rows_in_split * 100,
                "attack_percentage": attack_rows / rows_in_split * 100,
            }
        )

    pd.DataFrame(rows).to_csv(
        REPORT_DIR / "split_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )


def write_split_label_distribution(
    split_rows: Counter[str],
    split_label_counts: Counter[tuple[str, str, int]],
) -> None:
    """Ghi reports/split_label_distribution.csv."""
    rows: list[dict[str, object]] = []
    for (split_name, label, binary_label), count in sorted(split_label_counts.items()):
        rows.append(
            {
                "split": split_name,
                "Label": label,
                "BinaryLabel": binary_label,
                "rows": count,
                "percentage_within_split": count / split_rows[split_name] * 100,
            }
        )

    pd.DataFrame(rows).to_csv(
        REPORT_DIR / "split_label_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )


def write_split_source_distribution(
    split_rows: Counter[str],
    split_source_counts: Counter[tuple[str, str]],
) -> None:
    """Ghi reports/split_source_distribution.csv."""
    rows: list[dict[str, object]] = []
    for (split_name, source_file), count in sorted(split_source_counts.items()):
        rows.append(
            {
                "split": split_name,
                "SourceFile": source_file,
                "rows": count,
                "percentage_within_split": count / split_rows[split_name] * 100,
            }
        )

    pd.DataFrame(rows).to_csv(
        REPORT_DIR / "split_source_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )


def validate_split_ratios(
    total_rows: int,
    split_rows: Counter[str],
    split_binary_counts: Counter[tuple[str, int]],
) -> None:
    """Kiểm tra tỷ lệ split và độ lệch tỷ lệ ATTACK giữa các split."""
    expected_ratios = {
        "train": TRAIN_RATIO,
        "validation": VALIDATION_RATIO,
        "test": TEST_RATIO,
    }
    observed_attack_rates: list[float] = []

    for split_name, expected_ratio in expected_ratios.items():
        rows_in_split = split_rows[split_name]
        if rows_in_split == 0:
            raise ValueError(f"Split {split_name} không có dòng nào.")

        observed_ratio = rows_in_split / total_rows
        if abs(observed_ratio - expected_ratio) > RATIO_TOLERANCE:
            raise ValueError(
                f"Tỷ lệ {split_name}={observed_ratio:.6f} lệch quá mức "
                f"so với {expected_ratio:.2f}."
            )

        benign_rows = split_binary_counts[(split_name, 0)]
        attack_rows = split_binary_counts[(split_name, 1)]
        if benign_rows == 0 or attack_rows == 0:
            raise ValueError(f"Split {split_name} phải có cả BENIGN và ATTACK.")

        observed_attack_rates.append(attack_rows / rows_in_split)

    attack_rate_gap = max(observed_attack_rates) - min(observed_attack_rates)
    if attack_rate_gap > ATTACK_RATE_TOLERANCE:
        raise ValueError(
            "Chênh lệch tỷ lệ ATTACK giữa các split vượt 0,1 điểm phần trăm: "
            f"{attack_rate_gap * 100:.4f}."
        )


def validate_split_files(
    input_schema: pa.Schema,
    feature_columns: list[str],
) -> Counter[str]:
    """Kiểm tra schema, NaN, +/-inf và BinaryLabel trong các file split."""
    split_rows: Counter[str] = Counter()

    for split_name in SPLIT_NAMES.values():
        split_dir = SPLIT_DATA_DIR / split_name
        split_files = sorted(split_dir.glob("*.parquet"))
        if not split_files:
            raise FileNotFoundError(f"Split {split_name} không có file Parquet.")

        for parquet_file in split_files:
            parquet = pq.ParquetFile(parquet_file)
            if not parquet.schema_arrow.equals(input_schema, check_metadata=False):
                raise ValueError(f"{parquet_file} có schema khác input clean.")

            df = pd.read_parquet(parquet_file, engine="pyarrow")
            split_rows[split_name] += len(df)

            if len(feature_columns) != EXPECTED_FEATURE_COUNT:
                raise ValueError("Số feature sau split không đúng 69.")

            missing_features = set(feature_columns) - set(df.columns)
            if missing_features:
                raise ValueError(
                    f"{parquet_file} thiếu feature: {sorted(missing_features)}"
                )

            if df[feature_columns].isna().any().any():
                raise ValueError(f"{parquet_file} vẫn còn NaN trong feature.")

            if np.isinf(df[feature_columns].select_dtypes(include=[np.number])).any().any():
                raise ValueError(f"{parquet_file} vẫn còn +/-inf trong feature.")

            binary_values = set(df[BINARY_LABEL_COLUMN].unique().tolist())
            if not binary_values.issubset({0, 1}):
                raise ValueError(
                    f"{parquet_file} có BinaryLabel ngoài 0/1: {sorted(binary_values)}"
                )

    return split_rows


def validate_outputs(
    total_rows: int,
    split_code: np.ndarray,
    input_schema: pa.Schema,
    feature_columns: list[str],
    report_split_rows: Counter[str],
    split_binary_counts: Counter[tuple[str, int]],
) -> None:
    """Chạy toàn bộ kiểm tra bắt buộc sau khi ghi dữ liệu."""
    validate_split_code(split_code)
    validate_split_ratios(total_rows, report_split_rows, split_binary_counts)

    expected_rows = {
        split_name: int(np.sum(split_code == code))
        for code, split_name in SPLIT_NAMES.items()
    }
    for split_name, expected_count in expected_rows.items():
        if report_split_rows[split_name] != expected_count:
            raise ValueError(
                f"{split_name} ghi {report_split_rows[split_name]:,} dòng, "
                f"nhưng split_code có {expected_count:,} dòng."
            )

    output_split_rows = validate_split_files(input_schema, feature_columns)
    for split_name in SPLIT_NAMES.values():
        if output_split_rows[split_name] != report_split_rows[split_name]:
            raise ValueError(f"Số dòng report và Parquet không khớp ở {split_name}.")

    if sum(output_split_rows.values()) != total_rows:
        raise ValueError("Tổng dòng train + validation + test khác tổng input.")


def print_split_summary(
    total_rows: int,
    split_rows: Counter[str],
    split_binary_counts: Counter[tuple[str, int]],
) -> None:
    """In số dòng và tỷ lệ lớp của từng split."""
    print("\nTỔNG KẾT SPLIT")
    for split_name in SPLIT_NAMES.values():
        rows_in_split = split_rows[split_name]
        benign_rows = split_binary_counts[(split_name, 0)]
        attack_rows = split_binary_counts[(split_name, 1)]
        print(
            f"{split_name}: {rows_in_split:,} dòng "
            f"({rows_in_split / total_rows * 100:.2f}%), "
            f"BENIGN={benign_rows:,} ({benign_rows / rows_in_split * 100:.2f}%), "
            f"ATTACK={attack_rows:,} ({attack_rows / rows_in_split * 100:.2f}%)"
        )


def main() -> None:
    """Chia CICIDS2017_clean thành train/validation/test có stratify nhị phân."""
    feature_columns = read_feature_columns()
    parquet_files = find_clean_parquet_files()
    input_schema, _, _, total_rows = inspect_input_schema(parquet_files, feature_columns)

    print(f"Tìm thấy {len(parquet_files)} part sạch.")
    print(f"Tổng dòng input: {total_rows:,}")
    print(f"Số feature: {len(feature_columns)}")

    binary_labels = load_binary_labels(parquet_files, total_rows)
    split_code = create_split_code(binary_labels)

    (
        split_rows,
        split_binary_counts,
        split_label_counts,
        split_source_counts,
    ) = write_split_parts(parquet_files, split_code)

    write_split_summary(total_rows, split_rows, split_binary_counts)
    write_split_label_distribution(split_rows, split_label_counts)
    write_split_source_distribution(split_rows, split_source_counts)

    validate_outputs(
        total_rows,
        split_code,
        input_schema,
        feature_columns,
        split_rows,
        split_binary_counts,
    )
    print_split_summary(total_rows, split_rows, split_binary_counts)


if __name__ == "__main__":
    main()

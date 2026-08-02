"""Phan tich SourceFile trong train split de lap ke hoach source-holdout.

Script chi doc cac cot SourceFile, Label va BinaryLabel tu train Parquet.
Khong doc feature vao DataFrame, khong truy cap validation/test, khong train
model va khong load joblib.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = PROJECT_ROOT / "data" / "processed" / "CICIDS2017_splits" / "train"
REPORTS_DIR = PROJECT_ROOT / "reports"

FEATURE_COLUMNS_PATH = REPORTS_DIR / "final_feature_columns.txt"
SPLIT_SUMMARY_PATH = REPORTS_DIR / "split_summary.csv"
SPLIT_SOURCE_DISTRIBUTION_PATH = REPORTS_DIR / "split_source_distribution.csv"

SOURCE_SUMMARY_PATH = REPORTS_DIR / "train_source_summary.csv"
SOURCE_LABEL_DISTRIBUTION_PATH = REPORTS_DIR / "train_source_label_distribution.csv"
HOLDOUT_COVERAGE_PATH = REPORTS_DIR / "source_holdout_label_coverage.csv"
FOLD_PLAN_PATH = REPORTS_DIR / "source_holdout_fold_plan.csv"
MARKDOWN_PATH = REPORTS_DIR / "source_holdout_plan.md"

REQUIRED_COLUMNS = ["SourceFile", "Label", "BinaryLabel"]
METADATA_COLUMNS = {"SourceFile", "Label", "BinaryLabel"}
BENIGN_LABEL = "BENIGN"


@dataclass(frozen=True)
class TrainReports:
    """Thong tin mong doi tu cac report split da co."""

    expected_train_rows: int
    expected_source_rows: dict[str, int]


@dataclass
class SourceStats:
    """Thong ke toi thieu duoc cong don tu train split."""

    source_label_counts: Counter[tuple[str, str, int]]
    source_binary_counts: Counter[tuple[str, int]]
    label_binary_counts: Counter[tuple[str, int]]
    source_rows: Counter[str]
    total_rows: int = 0


def read_feature_columns(path: Path) -> list[str]:
    """Doc danh sach feature chi de kiem tra schema, khong doc vao DataFrame."""
    if not path.exists():
        raise FileNotFoundError(f"Thieu file feature columns: {path}")

    features = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    features = [feature for feature in features if feature]
    if len(features) != 69:
        raise ValueError(f"Can dung 69 feature, hien co {len(features)} trong {path}.")
    duplicated = sorted({feature for feature in features if features.count(feature) > 1})
    if duplicated:
        raise ValueError(f"Feature bi trung trong {path}: {duplicated}")
    forbidden = sorted(METADATA_COLUMNS.intersection(features))
    if forbidden:
        raise ValueError(f"Feature list khong duoc chua metadata columns: {forbidden}")
    return features


def require_columns(df: pd.DataFrame, path: Path, columns: Iterable[str]) -> None:
    """Kiem tra cac cot bat buoc trong report."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{path} thieu cot bat buoc: {missing}")


def read_train_reports() -> TrainReports:
    """Doc split_summary va split_source_distribution de doi chieu train."""
    if not SPLIT_SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Thieu split summary: {SPLIT_SUMMARY_PATH}")
    if not SPLIT_SOURCE_DISTRIBUTION_PATH.exists():
        raise FileNotFoundError(
            f"Thieu split source distribution: {SPLIT_SOURCE_DISTRIBUTION_PATH}"
        )

    split_summary = pd.read_csv(SPLIT_SUMMARY_PATH)
    require_columns(split_summary, SPLIT_SUMMARY_PATH, ["split", "rows"])
    train_rows = split_summary[split_summary["split"] == "train"]
    if len(train_rows) != 1:
        raise ValueError(
            f"{SPLIT_SUMMARY_PATH} phai co dung 1 dong split='train', hien co {len(train_rows)}."
        )
    expected_train_rows = int(train_rows.iloc[0]["rows"])

    source_distribution = pd.read_csv(SPLIT_SOURCE_DISTRIBUTION_PATH)
    require_columns(
        source_distribution,
        SPLIT_SOURCE_DISTRIBUTION_PATH,
        ["split", "SourceFile", "rows"],
    )
    train_sources = source_distribution[source_distribution["split"] == "train"].copy()
    if train_sources.empty:
        raise ValueError(f"{SPLIT_SOURCE_DISTRIBUTION_PATH} khong co dong split='train'.")
    if train_sources["SourceFile"].isna().any():
        raise ValueError(f"{SPLIT_SOURCE_DISTRIBUTION_PATH} co SourceFile NaN.")

    train_sources["SourceFile"] = train_sources["SourceFile"].astype(str).str.strip()
    if (train_sources["SourceFile"] == "").any():
        raise ValueError(f"{SPLIT_SOURCE_DISTRIBUTION_PATH} co SourceFile rong.")
    if train_sources["SourceFile"].duplicated().any():
        duplicated = sorted(train_sources.loc[train_sources["SourceFile"].duplicated(), "SourceFile"])
        raise ValueError(f"{SPLIT_SOURCE_DISTRIBUTION_PATH} co SourceFile trung: {duplicated}")

    expected_source_rows = {
        str(row["SourceFile"]): int(row["rows"]) for _, row in train_sources.iterrows()
    }
    if sum(expected_source_rows.values()) != expected_train_rows:
        raise ValueError(
            "Tong rows cua split_source_distribution train khong khop split_summary train."
        )

    return TrainReports(
        expected_train_rows=expected_train_rows,
        expected_source_rows=expected_source_rows,
    )


def find_train_parts(train_dir: Path) -> list[Path]:
    """Tim cac Parquet part cua train split."""
    if not train_dir.exists():
        raise FileNotFoundError(f"Thieu thu muc train split: {train_dir}")
    parts = sorted(train_dir.glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"Khong tim thay Parquet part trong {train_dir}")
    return parts


def inspect_train_parquet_metadata(parts: list[Path], feature_columns: list[str]) -> int:
    """Kiem tra schema Parquet bang metadata va tra ve tong so row metadata."""
    metadata_rows = 0
    expected_schema: list[str] | None = None
    expected_columns = set(feature_columns).union(REQUIRED_COLUMNS)

    for part in parts:
        parquet_file = pq.ParquetFile(part)
        schema_names = list(parquet_file.schema_arrow.names)
        if expected_schema is None:
            expected_schema = schema_names
        elif schema_names != expected_schema:
            raise ValueError(f"Schema cua {part} khong giong Parquet part dau tien.")

        missing_required = [column for column in REQUIRED_COLUMNS if column not in schema_names]
        if missing_required:
            raise ValueError(f"{part} thieu cot metadata bat buoc: {missing_required}")

        missing_features = [column for column in feature_columns if column not in schema_names]
        if missing_features:
            raise ValueError(f"{part} thieu feature trong final_feature_columns: {missing_features}")

        unexpected_missing = expected_columns.difference(schema_names)
        if unexpected_missing:
            raise ValueError(f"{part} thieu cot mong doi: {sorted(unexpected_missing)}")

        metadata_rows += parquet_file.metadata.num_rows

    return metadata_rows


def validate_part_frame(df: pd.DataFrame, part: Path) -> pd.DataFrame:
    """Kiem tra va chuan hoa 3 cot metadata doc tu mot Parquet part."""
    if list(df.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"{part} chi duoc doc dung cac cot {REQUIRED_COLUMNS}.")

    if df["SourceFile"].isna().any():
        raise ValueError(f"{part} co SourceFile NaN.")
    if df["Label"].isna().any():
        raise ValueError(f"{part} co Label NaN.")
    if df["BinaryLabel"].isna().any():
        raise ValueError(f"{part} co BinaryLabel NaN.")

    cleaned = df.copy()
    cleaned["SourceFile"] = cleaned["SourceFile"].astype(str).str.strip()
    cleaned["Label"] = cleaned["Label"].astype(str).str.strip()
    if (cleaned["SourceFile"] == "").any():
        raise ValueError(f"{part} co SourceFile rong.")
    if (cleaned["Label"] == "").any():
        raise ValueError(f"{part} co Label rong.")

    binary = pd.to_numeric(cleaned["BinaryLabel"], errors="coerce")
    if binary.isna().any():
        raise ValueError(f"{part} co BinaryLabel khong phai so.")
    if not binary.isin([0, 1]).all():
        bad_values = sorted(binary.loc[~binary.isin([0, 1])].unique().tolist())
        raise ValueError(f"{part} co BinaryLabel ngoai {{0, 1}}: {bad_values}")
    cleaned["BinaryLabel"] = binary.astype("int8")
    return cleaned


def aggregate_train_sources(parts: list[Path]) -> SourceStats:
    """Doc tung part chi voi 3 cot metadata va cong don group counts."""
    stats = SourceStats(
        source_label_counts=Counter(),
        source_binary_counts=Counter(),
        label_binary_counts=Counter(),
        source_rows=Counter(),
    )

    for part_index, part in enumerate(parts, start=1):
        table = pq.read_table(part, columns=REQUIRED_COLUMNS)
        df = validate_part_frame(table.to_pandas(), part)

        grouped = df.groupby(REQUIRED_COLUMNS, dropna=False).size()
        for (source_file, label, binary_label), rows in grouped.items():
            key = (str(source_file), str(label), int(binary_label))
            count = int(rows)
            stats.source_label_counts[key] += count
            stats.source_binary_counts[(key[0], key[2])] += count
            stats.label_binary_counts[(key[1], key[2])] += count
            stats.source_rows[key[0]] += count
            stats.total_rows += count

        print(f"Read train part {part_index}/{len(parts)}: {part.name} rows={len(df)}")

    return stats


def validate_label_mapping(stats: SourceStats) -> None:
    """Kiem tra moi Label chi anh xa den mot BinaryLabel hop le."""
    label_to_binary: dict[str, set[int]] = defaultdict(set)
    for label, binary_label in stats.label_binary_counts:
        label_to_binary[label].add(binary_label)

    invalid = {label: values for label, values in label_to_binary.items() if len(values) != 1}
    if invalid:
        raise ValueError(f"Mot so Label anh xa den nhieu BinaryLabel: {invalid}")

    for label, binary_values in label_to_binary.items():
        binary_label = next(iter(binary_values))
        if label == BENIGN_LABEL and binary_label != 0:
            raise ValueError("BENIGN phai anh xa BinaryLabel=0.")
        if label != BENIGN_LABEL and binary_label != 1:
            raise ValueError(f"Label attack {label!r} phai anh xa BinaryLabel=1.")


def build_source_summary(stats: SourceStats) -> pd.DataFrame:
    """Tao bang tong quan theo SourceFile."""
    rows: list[dict[str, object]] = []

    for source_file in sorted(stats.source_rows):
        total_rows = stats.source_rows[source_file]
        benign_rows = stats.source_binary_counts[(source_file, 0)]
        attack_rows = stats.source_binary_counts[(source_file, 1)]
        labels = {
            label
            for src, label, _binary_label in stats.source_label_counts
            if src == source_file
        }
        attack_labels = {
            label
            for src, label, binary_label in stats.source_label_counts
            if src == source_file and binary_label == 1
        }

        rows.append(
            {
                "SourceFile": source_file,
                "rows": total_rows,
                "percentage_of_train": total_rows / stats.total_rows * 100.0,
                "benign_rows": benign_rows,
                "attack_rows": attack_rows,
                "benign_percentage": benign_rows / total_rows * 100.0,
                "attack_percentage": attack_rows / total_rows * 100.0,
                "unique_labels": len(labels),
                "unique_attack_labels": len(attack_labels),
                "has_benign": benign_rows > 0,
                "has_attack": attack_rows > 0,
                "supports_binary_metrics": benign_rows > 0 and attack_rows > 0,
            }
        )

    return pd.DataFrame(rows)


def build_source_label_distribution(stats: SourceStats) -> pd.DataFrame:
    """Tao phan bo Label trong tung SourceFile."""
    rows: list[dict[str, object]] = []
    for (source_file, label, binary_label), count in stats.source_label_counts.items():
        source_rows = stats.source_rows[source_file]
        rows.append(
            {
                "SourceFile": source_file,
                "Label": label,
                "BinaryLabel": binary_label,
                "rows": count,
                "percentage_within_source": count / source_rows * 100.0,
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values(
        ["SourceFile", "BinaryLabel", "rows"],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def build_holdout_coverage(stats: SourceStats) -> pd.DataFrame:
    """Tao bang seen/unseen label cho moi SourceFile khi lam holdout."""
    rows: list[dict[str, object]] = []

    for source_file in sorted(stats.source_rows):
        source_label_rows = [
            (label, binary_label, count)
            for (src, label, binary_label), count in stats.source_label_counts.items()
            if src == source_file
        ]
        for label, binary_label, holdout_rows in sorted(
            source_label_rows,
            key=lambda item: (item[1], item[0]),
        ):
            remaining_rows = stats.label_binary_counts[(label, binary_label)] - holdout_rows
            if binary_label == 0:
                coverage_type = "benign"
            elif remaining_rows > 0:
                coverage_type = "seen_attack"
            else:
                coverage_type = "unseen_attack"

            rows.append(
                {
                    "holdout_source": source_file,
                    "Label": label,
                    "BinaryLabel": binary_label,
                    "holdout_rows": holdout_rows,
                    "label_rows_in_remaining_sources": remaining_rows,
                    "seen_in_remaining_sources": remaining_rows > 0,
                    "coverage_type": coverage_type,
                }
            )

    return pd.DataFrame(rows)


def build_fold_plan(stats: SourceStats, coverage: pd.DataFrame) -> pd.DataFrame:
    """Tao ke hoach leave-one-source-out theo tung SourceFile."""
    rows: list[dict[str, object]] = []
    total_benign = sum(count for (_source, binary), count in stats.source_binary_counts.items() if binary == 0)
    total_attack = sum(count for (_source, binary), count in stats.source_binary_counts.items() if binary == 1)

    for source_file in sorted(stats.source_rows):
        holdout_rows = stats.source_rows[source_file]
        holdout_benign = stats.source_binary_counts[(source_file, 0)]
        holdout_attack = stats.source_binary_counts[(source_file, 1)]
        source_coverage = coverage[coverage["holdout_source"] == source_file]
        attack_coverage = source_coverage[source_coverage["BinaryLabel"] == 1]
        seen_attack = attack_coverage[attack_coverage["coverage_type"] == "seen_attack"]
        unseen_attack = attack_coverage[attack_coverage["coverage_type"] == "unseen_attack"]

        remaining_rows = stats.total_rows - holdout_rows
        remaining_benign = total_benign - holdout_benign
        remaining_attack = total_attack - holdout_attack

        rows.append(
            {
                "holdout_source": source_file,
                "holdout_rows": holdout_rows,
                "holdout_benign_rows": holdout_benign,
                "holdout_attack_rows": holdout_attack,
                "supports_binary_metrics": holdout_benign > 0 and holdout_attack > 0,
                "attack_label_count": int(attack_coverage["Label"].nunique()),
                "seen_attack_label_count": int(seen_attack["Label"].nunique()),
                "unseen_attack_label_count": int(unseen_attack["Label"].nunique()),
                "seen_attack_rows": int(seen_attack["holdout_rows"].sum()),
                "unseen_attack_rows": int(unseen_attack["holdout_rows"].sum()),
                "remaining_train_rows": remaining_rows,
                "remaining_benign_rows": remaining_benign,
                "remaining_attack_rows": remaining_attack,
                "eligible_for_hgb_holdout": (
                    holdout_rows > 0 and remaining_benign > 0 and remaining_attack > 0
                ),
            }
        )

    return pd.DataFrame(rows)


def validate_outputs(
    *,
    stats: SourceStats,
    train_reports: TrainReports,
    source_summary: pd.DataFrame,
    label_distribution: pd.DataFrame,
    coverage: pd.DataFrame,
    fold_plan: pd.DataFrame,
    metadata_rows: int,
) -> None:
    """Chay cac kiem tra bat buoc tren thong ke SourceFile."""
    if metadata_rows != train_reports.expected_train_rows:
        raise ValueError(
            f"Parquet metadata rows={metadata_rows} khong khop split_summary train="
            f"{train_reports.expected_train_rows}."
        )
    if stats.total_rows != train_reports.expected_train_rows:
        raise ValueError(
            f"Train row count={stats.total_rows} khong khop split_summary="
            f"{train_reports.expected_train_rows}."
        )
    if int(source_summary["rows"].sum()) != stats.total_rows:
        raise ValueError("Tong rows trong train_source_summary khong bang tong train.")
    if int(label_distribution["rows"].sum()) != stats.total_rows:
        raise ValueError("Tong rows trong train_source_label_distribution khong bang tong train.")

    for _, row in source_summary.iterrows():
        if int(row["benign_rows"]) + int(row["attack_rows"]) != int(row["rows"]):
            raise ValueError(f"benign_rows + attack_rows khong bang rows cho {row['SourceFile']}.")

    actual_source_rows = dict(zip(source_summary["SourceFile"], source_summary["rows"]))
    if actual_source_rows != train_reports.expected_source_rows:
        raise ValueError(
            "Rows theo SourceFile khong khop split_source_distribution cho train split."
        )

    validate_label_mapping(stats)

    for _, row in fold_plan.iterrows():
        if int(row["remaining_train_rows"]) + int(row["holdout_rows"]) != stats.total_rows:
            raise ValueError(
                f"remaining_train_rows + holdout_rows khong bang tong train cho "
                f"{row['holdout_source']}."
            )
        if int(row["seen_attack_rows"]) + int(row["unseen_attack_rows"]) != int(row["holdout_attack_rows"]):
            raise ValueError(
                f"seen_attack_rows + unseen_attack_rows khong bang holdout_attack_rows "
                f"cho {row['holdout_source']}."
            )

    if not set(coverage["coverage_type"]).issubset({"benign", "seen_attack", "unseen_attack"}):
        raise ValueError("coverage_type co gia tri ngoai tap cho phep.")


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> list[str]:
    """Tao Markdown table don gian, khong phu thuoc tabulate."""
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, separator]
    for row in rows:
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return lines


def write_markdown_report(
    source_summary: pd.DataFrame,
    fold_plan: pd.DataFrame,
    coverage: pd.DataFrame,
    total_rows: int,
) -> None:
    """Ghi Markdown plan cho thiet ke source-holdout."""
    summary_rows = []
    for _, row in source_summary.iterrows():
        summary_rows.append(
            {
                "SourceFile": row["SourceFile"],
                "rows": int(row["rows"]),
                "benign_rows": int(row["benign_rows"]),
                "attack_rows": int(row["attack_rows"]),
                "unique_attack_labels": int(row["unique_attack_labels"]),
            }
        )

    mixed_folds = fold_plan[
        (fold_plan["holdout_benign_rows"] > 0) & (fold_plan["holdout_attack_rows"] > 0)
    ]["holdout_source"].tolist()
    benign_only_folds = fold_plan[
        (fold_plan["holdout_benign_rows"] > 0) & (fold_plan["holdout_attack_rows"] == 0)
    ]["holdout_source"].tolist()

    unseen_lines: list[str] = []
    for source_file in sorted(fold_plan["holdout_source"].tolist()):
        unseen = coverage[
            (coverage["holdout_source"] == source_file)
            & (coverage["coverage_type"] == "unseen_attack")
        ]
        labels = [
            f"{label} ({int(rows):,} rows)"
            for label, rows in zip(unseen["Label"], unseen["holdout_rows"])
        ]
        unseen_lines.append(
            f"- {source_file}: {', '.join(labels) if labels else 'None'}"
        )

    markdown = [
        "# Source Holdout Plan",
        "",
        f"- Total SourceFile: {len(source_summary)}",
        f"- Total train rows: {total_rows:,}",
        "",
        "## Source Summary",
        "",
        *markdown_table(
            summary_rows,
            ["SourceFile", "rows", "benign_rows", "attack_rows", "unique_attack_labels"],
        ),
        "",
        "## Folds With BENIGN And ATTACK",
        "",
        *(f"- {source}" for source in mixed_folds),
        "",
        "## BENIGN-Only Folds",
        "",
        *(f"- {source}" for source in benign_only_folds),
        "",
        "## Unseen Attack Labels By Holdout Source",
        "",
        *unseen_lines,
        "",
        "## Notes",
        "",
        "- This is only an experiment design analysis.",
        "- No source-holdout model has been trained.",
        "- Validation and test are not used.",
        "- SourceFile is only used to split groups, not as a training feature.",
        "",
    ]
    MARKDOWN_PATH.write_text("\n".join(markdown), encoding="utf-8")


def write_reports(
    source_summary: pd.DataFrame,
    label_distribution: pd.DataFrame,
    coverage: pd.DataFrame,
    fold_plan: pd.DataFrame,
    total_rows: int,
) -> None:
    """Ghi cac report moi cho phan tich source-holdout."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    source_summary.to_csv(SOURCE_SUMMARY_PATH, index=False)
    label_distribution.to_csv(SOURCE_LABEL_DISTRIBUTION_PATH, index=False)
    coverage.to_csv(HOLDOUT_COVERAGE_PATH, index=False)
    fold_plan.to_csv(FOLD_PLAN_PATH, index=False)
    write_markdown_report(source_summary, fold_plan, coverage, total_rows)


def print_fold_plan(fold_plan: pd.DataFrame) -> None:
    """In bang ngan khi chay script sau nay."""
    columns = [
        "holdout_source",
        "holdout_rows",
        "holdout_benign_rows",
        "holdout_attack_rows",
        "unseen_attack_label_count",
        "eligible_for_hgb_holdout",
    ]
    print("\nSource-holdout fold plan:")
    print(fold_plan[columns].to_string(index=False))


def main() -> None:
    """Entry point."""
    feature_columns = read_feature_columns(FEATURE_COLUMNS_PATH)
    train_reports = read_train_reports()
    parts = find_train_parts(TRAIN_DIR)
    metadata_rows = inspect_train_parquet_metadata(parts, feature_columns)

    stats = aggregate_train_sources(parts)
    source_summary = build_source_summary(stats)
    label_distribution = build_source_label_distribution(stats)
    coverage = build_holdout_coverage(stats)
    fold_plan = build_fold_plan(stats, coverage)

    validate_outputs(
        stats=stats,
        train_reports=train_reports,
        source_summary=source_summary,
        label_distribution=label_distribution,
        coverage=coverage,
        fold_plan=fold_plan,
        metadata_rows=metadata_rows,
    )
    write_reports(source_summary, label_distribution, coverage, fold_plan, stats.total_rows)
    print_fold_plan(fold_plan)
    print(f"\nWrote: {SOURCE_SUMMARY_PATH}")
    print(f"Wrote: {SOURCE_LABEL_DISTRIBUTION_PATH}")
    print(f"Wrote: {HOLDOUT_COVERAGE_PATH}")
    print(f"Wrote: {FOLD_PLAN_PATH}")
    print(f"Wrote: {MARKDOWN_PATH}")


if __name__ == "__main__":
    main()

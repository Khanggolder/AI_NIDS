"""Đọc mẫu validation theo part với bộ nhớ giới hạn cho demo Streamlit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from src.demo.demo_utils import DemoArtifactError, project_path, read_csv_report


MAX_CACHED_SAMPLE_ROWS = 500
METADATA_COLUMNS = ["Label", "BinaryLabel", "SourceFile"]
VALIDATION_DIRECTORY = project_path(
    "data", "processed", "CICIDS2017_splits", "validation"
)
LABEL_DISTRIBUTION_REPORT = project_path("reports", "split_label_distribution.csv")


def list_validation_parts() -> list[Path]:
    """Trả danh sách part validation đã sắp xếp, không truy cập split khác."""
    if not VALIDATION_DIRECTORY.is_dir():
        raise DemoArtifactError(
            f"Không tìm thấy thư mục validation: {VALIDATION_DIRECTORY}"
        )
    parts = sorted(VALIDATION_DIRECTORY.glob("*.parquet"), key=lambda path: path.name)
    if not parts:
        raise DemoArtifactError("Thư mục validation không có Parquet part.")
    return parts


def validation_labels() -> list[str]:
    """Đọc danh sách Label hiện có trong validation từ report đã kiểm tra."""
    distribution = read_csv_report(str(LABEL_DISTRIBUTION_REPORT))
    required = {"split", "Label", "BinaryLabel", "rows"}
    if not required.issubset(distribution.columns):
        raise DemoArtifactError("split_label_distribution.csv thiếu cột bắt buộc.")
    rows = distribution.loc[distribution["split"] == "validation"].copy()
    if rows.empty:
        raise DemoArtifactError("Không có phân bố Label của validation trong report.")
    rows["Label"] = rows["Label"].astype(str).str.strip()
    if (rows["Label"] == "").any():
        raise DemoArtifactError("Report validation chứa Label rỗng.")
    preferred = [
        "BENIGN",
        "DDoS",
        "DoS Hulk",
        "PortScan",
        "Bot",
        "Web Attack - Brute Force",
        "Web Attack - XSS",
        "FTP-Patator",
        "SSH-Patator",
    ]
    available = set(rows["Label"])
    ordered = [label for label in preferred if label in available]
    ordered.extend(sorted(available.difference(ordered)))
    return ordered


def _validation_binary_counts() -> dict[int, int]:
    distribution = read_csv_report(str(LABEL_DISTRIBUTION_REPORT))
    rows = distribution.loc[distribution["split"] == "validation"]
    counts = rows.groupby("BinaryLabel", dropna=False)["rows"].sum().to_dict()
    normalized = {int(label): int(count) for label, count in counts.items()}
    if set(normalized) != {0, 1}:
        raise DemoArtifactError(
            f"BinaryLabel validation trong report phải là 0 và 1, nhận {sorted(normalized)}."
        )
    return normalized


def _stratified_quotas(sample_size: int) -> dict[int, int]:
    """Phân bổ số dòng theo tỷ lệ lớp, giữ cả hai lớp khi sample_size >= 2."""
    counts = _validation_binary_counts()
    total = sum(counts.values())
    attack_quota = int(round(sample_size * counts[1] / total))
    if sample_size >= 2:
        attack_quota = min(max(attack_quota, 1), sample_size - 1)
    else:
        attack_quota = 0
    return {0: sample_size - attack_quota, 1: attack_quota}


def _keep_smallest_priorities(
    current: pd.DataFrame | None,
    candidates: pd.DataFrame,
    priorities: np.ndarray,
    quota: int,
) -> pd.DataFrame | None:
    """Giữ reservoir gồm các khóa ngẫu nhiên nhỏ nhất trên toàn bộ part."""
    if quota <= 0 or candidates.empty:
        return current
    if len(candidates) > quota:
        positions = np.argpartition(priorities, quota - 1)[:quota]
        candidates = candidates.iloc[positions].copy()
        priorities = priorities[positions]
    else:
        candidates = candidates.copy()
    candidates["__sample_priority"] = priorities
    combined = candidates if current is None else pd.concat([current, candidates], ignore_index=True)
    if len(combined) > quota:
        combined = combined.nsmallest(quota, "__sample_priority")
    return combined.reset_index(drop=True)


def _validate_sample(sample: pd.DataFrame, feature_columns: tuple[str, ...]) -> None:
    required = list(feature_columns) + METADATA_COLUMNS
    if list(sample.columns) != required:
        raise DemoArtifactError("Mẫu validation thiếu cột hoặc sai thứ tự.")
    if sample["Label"].isna().any() or sample["SourceFile"].isna().any():
        raise DemoArtifactError("Mẫu validation chứa Label hoặc SourceFile bị thiếu.")
    if (sample["Label"].astype(str).str.strip() == "").any():
        raise DemoArtifactError("Mẫu validation chứa Label rỗng.")
    if (sample["SourceFile"].astype(str).str.strip() == "").any():
        raise DemoArtifactError("Mẫu validation chứa SourceFile rỗng.")
    labels = set(pd.to_numeric(sample["BinaryLabel"], errors="raise").astype(int).unique())
    if not labels.issubset({0, 1}):
        raise DemoArtifactError(f"BinaryLabel mẫu không hợp lệ: {sorted(labels)}")
    feature_frame = sample.loc[:, list(feature_columns)]
    non_numeric = [
        column
        for column in feature_frame
        if not pd.api.types.is_numeric_dtype(feature_frame[column])
    ]
    if non_numeric:
        raise DemoArtifactError("Feature validation không phải kiểu số: " + ", ".join(non_numeric))
    if not np.isfinite(feature_frame.to_numpy(dtype=np.float64, copy=False)).all():
        raise DemoArtifactError("Mẫu validation chứa NaN hoặc +/-inf trong feature.")


@st.cache_data(show_spinner=False, max_entries=32)
def load_validation_sample(
    feature_columns: tuple[str, ...],
    mode: str,
    selected_label: str | None,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    """Lấy mẫu xác định từ validation mà không concat toàn bộ dataset."""
    if len(feature_columns) != 69:
        raise DemoArtifactError("Sampler yêu cầu đúng 69 feature.")
    if not 1 <= sample_size <= MAX_CACHED_SAMPLE_ROWS:
        raise DemoArtifactError(
            f"Số dòng mẫu phải từ 1 đến {MAX_CACHED_SAMPLE_ROWS}."
        )
    if mode not in {"label", "stratified"}:
        raise DemoArtifactError(f"Chế độ lấy mẫu không hợp lệ: {mode}")
    if mode == "label" and not selected_label:
        raise DemoArtifactError("Cần chọn Label trước khi tải mẫu.")

    required_columns = list(feature_columns) + METADATA_COLUMNS
    rng = np.random.default_rng(seed)
    if mode == "label":
        quotas: dict[object, int] = {str(selected_label): sample_size}
    else:
        quotas = _stratified_quotas(sample_size)
    reservoirs: dict[object, pd.DataFrame | None] = {key: None for key in quotas}
    observed: dict[object, int] = {key: 0 for key in quotas}

    for part_path in list_validation_parts():
        try:
            schema_names = pq.ParquetFile(part_path).schema_arrow.names
            missing = [column for column in required_columns if column not in schema_names]
            if missing:
                raise DemoArtifactError(
                    f"{part_path.name} thiếu cột: {', '.join(missing)}"
                )
            part = pq.read_table(part_path, columns=required_columns).to_pandas()
        except DemoArtifactError:
            raise
        except Exception as exc:
            raise DemoArtifactError(f"Không thể đọc {part_path.name}: {exc}") from exc

        for key, quota in quotas.items():
            if mode == "label":
                mask = part["Label"].astype(str).str.strip().eq(str(key))
            else:
                mask = pd.to_numeric(part["BinaryLabel"], errors="coerce").eq(int(key))
            candidates = part.loc[mask, required_columns]
            observed[key] += len(candidates)
            priorities = rng.random(len(candidates))
            reservoirs[key] = _keep_smallest_priorities(
                reservoirs[key], candidates, priorities, quota
            )

    selected_frames: list[pd.DataFrame] = []
    for key, quota in quotas.items():
        reservoir = reservoirs[key]
        if reservoir is None or len(reservoir) < quota:
            raise DemoArtifactError(
                f"Không đủ dòng cho nhóm {key}: cần {quota}, tìm thấy {observed[key]}."
            )
        selected_frames.append(reservoir)

    sample = pd.concat(selected_frames, ignore_index=True)
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample = sample.drop(columns="__sample_priority").loc[:, required_columns]
    _validate_sample(sample, feature_columns)
    return sample


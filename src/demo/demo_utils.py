"""Tiện ích đọc artifact và hiển thị lỗi cho ứng dụng demo."""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DemoArtifactError(RuntimeError):
    """Lỗi artifact đầu vào bị thiếu hoặc không hợp lệ."""


def project_path(*parts: str) -> Path:
    """Tạo đường dẫn tuyệt đối nằm trong repository hiện tại."""
    return PROJECT_ROOT.joinpath(*parts)


def require_file(path: Path, description: str) -> Path:
    """Kiểm tra file bắt buộc trước khi đọc."""
    if not path.is_file():
        raise DemoArtifactError(f"Không tìm thấy {description}: {path}")
    return path


@st.cache_data(show_spinner=False)
def read_csv_report(path_text: str) -> pd.DataFrame:
    """Đọc và cache một báo cáo CSV nhỏ."""
    path = require_file(Path(path_text), "báo cáo CSV")
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise DemoArtifactError(f"Không thể đọc báo cáo {path.name}: {exc}") from exc


@st.cache_data(show_spinner=False)
def read_json_artifact(path_text: str) -> dict[str, Any]:
    """Đọc và cache metadata JSON."""
    path = require_file(Path(path_text), "metadata JSON")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DemoArtifactError(f"Không thể đọc metadata {path.name}: {exc}") from exc


@st.cache_data(show_spinner=False)
def read_feature_columns(path_text: str) -> list[str]:
    """Đọc feature contract, giữ nguyên thứ tự."""
    path = require_file(Path(path_text), "feature contract")
    columns = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    columns = [column for column in columns if column]
    if len(columns) != 69:
        raise DemoArtifactError(
            f"Feature contract phải có 69 cột, nhưng tìm thấy {len(columns)}."
        )
    if len(columns) != len(set(columns)):
        raise DemoArtifactError("Feature contract chứa tên cột trùng nhau.")
    forbidden = {"Label", "BinaryLabel", "SourceFile"}
    overlap = forbidden.intersection(columns)
    if overlap:
        raise DemoArtifactError(
            "Feature contract chứa metadata không được dùng làm feature: "
            + ", ".join(sorted(overlap))
        )
    return columns


def show_image_or_warning(path: Path, caption: str) -> None:
    """Hiển thị ảnh nếu tồn tại, nếu thiếu thì đưa cảnh báo ngắn."""
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Thiếu hình minh họa: {path.name}")


def format_number(value: Any, digits: int = 6) -> str:
    """Định dạng số cho metric card, trả N/A khi giá trị không xác định."""
    if value is None or pd.isna(value):
        return "N/A"
    if isinstance(value, (int,)):
        return f"{value:,}"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def friendly_source_name(source: str) -> str:
    """Rút gọn tên SourceFile để bảng dễ đọc hơn."""
    name = str(source).replace(".pcap_ISCX.csv", "")
    replacements = {
        "Friday-WorkingHours-Afternoon-DDos": "Friday DDoS",
        "Friday-WorkingHours-Afternoon-PortScan": "Friday PortScan",
        "Friday-WorkingHours-Morning": "Friday Bot",
        "Monday-WorkingHours": "Monday",
        "Thursday-WorkingHours-Afternoon-Infilteration": "Thursday Infiltration",
        "Thursday-WorkingHours-Morning-WebAttacks": "Thursday WebAttacks",
        "Tuesday-WorkingHours": "Tuesday Patator",
        "Wednesday-workingHours": "Wednesday",
    }
    return replacements.get(name, name)


def show_technical_error(message: str, exc: Exception) -> None:
    """Hiển thị lỗi thân thiện và giấu traceback trong expander."""
    st.error(message)
    with st.expander("Chi tiết lỗi kỹ thuật"):
        st.code("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))

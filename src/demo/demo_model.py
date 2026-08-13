"""Nạp và dùng model HGB đã khóa cho demo validation offline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.demo.demo_utils import DemoArtifactError, read_feature_columns, require_file


FORBIDDEN_FEATURES = {"Label", "BinaryLabel", "SourceFile"}


@dataclass(frozen=True)
class DemoModelBundle:
    """Model và contract đã được kiểm tra để suy luận an toàn."""

    pipeline: Pipeline
    feature_columns: tuple[str, ...]
    metadata: dict[str, Any]
    threshold: float
    attack_class_index: int


@st.cache_resource(show_spinner="Đang nạp model HGB đã khóa...")
def load_demo_model(
    model_path_text: str,
    metadata_path_text: str,
    feature_path_text: str,
) -> DemoModelBundle:
    """Nạp model một lần và xác minh model, class, feature cùng threshold."""
    model_path = require_file(Path(model_path_text), "model HGB")
    metadata_path = require_file(Path(metadata_path_text), "metadata model HGB")
    feature_path = require_file(Path(feature_path_text), "feature contract")

    try:
        pipeline = joblib.load(model_path)
    except Exception as exc:
        raise DemoArtifactError(f"Không thể nạp model HGB: {exc}") from exc

    if not isinstance(pipeline, Pipeline):
        raise DemoArtifactError("Artifact HGB không phải sklearn Pipeline.")
    if "classifier" not in pipeline.named_steps:
        raise DemoArtifactError("Pipeline không có step 'classifier'.")
    classifier = pipeline.named_steps["classifier"]
    if not isinstance(classifier, HistGradientBoostingClassifier):
        raise DemoArtifactError(
            "Step 'classifier' không phải HistGradientBoostingClassifier."
        )
    if not callable(getattr(pipeline, "predict_proba", None)):
        raise DemoArtifactError("Pipeline không hỗ trợ predict_proba.")

    try:
        import json

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DemoArtifactError(f"Không thể đọc metadata model: {exc}") from exc

    features = read_feature_columns(str(feature_path))
    metadata_features = metadata.get("feature_columns")
    if metadata_features != features:
        raise DemoArtifactError(
            "Thứ tự feature trong metadata không khớp final_feature_columns.txt."
        )
    if len(features) != 69:
        raise DemoArtifactError("Model demo yêu cầu đúng 69 feature.")
    if FORBIDDEN_FEATURES.intersection(features):
        raise DemoArtifactError("Metadata Label/BinaryLabel/SourceFile lọt vào feature.")

    try:
        threshold = float(metadata["threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DemoArtifactError("Metadata thiếu threshold hợp lệ.") from exc
    if not np.isclose(threshold, 0.5, atol=0.0, rtol=0.0):
        raise DemoArtifactError(f"Threshold model phải là 0.5, nhận được {threshold}.")

    classes = np.asarray(getattr(classifier, "classes_", []))
    if not np.array_equal(classes, np.array([0, 1])):
        raise DemoArtifactError(f"classes_ phải là [0, 1], nhận được {classes.tolist()}.")
    attack_indices = np.flatnonzero(classes == 1)
    if len(attack_indices) != 1:
        raise DemoArtifactError("Không xác định được duy nhất cột xác suất ATTACK.")

    return DemoModelBundle(
        pipeline=pipeline,
        feature_columns=tuple(features),
        metadata=metadata,
        threshold=threshold,
        attack_class_index=int(attack_indices[0]),
    )


def validate_feature_frame(frame: pd.DataFrame, features: tuple[str, ...]) -> None:
    """Kiểm tra feature frame trước khi gọi model."""
    if list(frame.columns) != list(features):
        raise DemoArtifactError("Feature đầu vào thiếu cột hoặc sai thứ tự contract.")
    non_numeric = [column for column in frame if not pd.api.types.is_numeric_dtype(frame[column])]
    if non_numeric:
        raise DemoArtifactError("Feature không phải kiểu số: " + ", ".join(non_numeric))
    values = frame.to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(values).all():
        raise DemoArtifactError("Feature đầu vào chứa NaN hoặc +/-inf.")


def predict_flows(
    bundle: DemoModelBundle, sample: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Tính xác suất ATTACK và nhãn dự đoán tại threshold đã khóa."""
    missing = [column for column in bundle.feature_columns if column not in sample.columns]
    if missing:
        raise DemoArtifactError("Mẫu validation thiếu feature: " + ", ".join(missing))
    frame = sample.loc[:, list(bundle.feature_columns)]
    validate_feature_frame(frame, bundle.feature_columns)
    values = frame.to_numpy(dtype=np.float32, copy=False)

    try:
        probabilities = np.asarray(
            bundle.pipeline.predict_proba(values), dtype=np.float64
        )
    except Exception as exc:
        raise DemoArtifactError(f"predict_proba thất bại: {exc}") from exc
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise DemoArtifactError(
            f"predict_proba phải trả ma trận N x 2, nhận {probabilities.shape}."
        )
    attack_probability = probabilities[:, bundle.attack_class_index]
    if not np.isfinite(attack_probability).all():
        raise DemoArtifactError("Xác suất dự đoán chứa NaN hoặc +/-inf.")
    if ((attack_probability < 0.0) | (attack_probability > 1.0)).any():
        raise DemoArtifactError("Xác suất ATTACK nằm ngoài miền [0, 1].")
    predictions = (attack_probability >= bundle.threshold).astype(np.int8)
    return attack_probability, predictions

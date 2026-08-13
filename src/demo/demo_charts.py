"""Các biểu đồ matplotlib độc lập cho ứng dụng demo AI_NIDS."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def plot_demo_confusion_matrix(tn: int, fp: int, fn: int, tp: int) -> Figure:
    """Vẽ confusion matrix nhị phân của batch validation đang demo."""
    matrix = np.array([[tn, fp], [fn, tp]], dtype=int)
    figure, axis = plt.subplots(figsize=(5.4, 4.2))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["BENIGN", "ATTACK"])
    axis.set_yticks([0, 1], labels=["BENIGN", "ATTACK"])
    axis.set_xlabel("Dự đoán")
    axis.set_ylabel("Nhãn thật")
    axis.set_title("Confusion matrix của batch demo")
    cutoff = matrix.max() / 2 if matrix.size else 0
    for row in range(2):
        for column in range(2):
            color = "white" if matrix[row, column] > cutoff else "black"
            axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center", color=color)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    return figure


def plot_attack_probabilities(
    probabilities: np.ndarray,
    predictions: np.ndarray,
    truth: np.ndarray,
    threshold: float,
    max_rows: int = 30,
) -> Figure:
    """Vẽ xác suất ATTACK của tối đa 30 flow đầu tiên."""
    count = min(len(probabilities), max_rows)
    shown_probability = np.asarray(probabilities[:count], dtype=float)
    shown_prediction = np.asarray(predictions[:count], dtype=int)
    shown_truth = np.asarray(truth[:count], dtype=int)
    colors = []
    for actual, predicted in zip(shown_truth, shown_prediction):
        if actual == predicted:
            colors.append("#4f7f67")
        elif actual == 0:
            colors.append("#b8893c")
        else:
            colors.append("#a65353")

    height = max(4.0, count * 0.28)
    figure, axis = plt.subplots(figsize=(8.0, height))
    positions = np.arange(count)
    axis.barh(positions, shown_probability, color=colors)
    axis.axvline(threshold, color="#303030", linestyle="--", linewidth=1.4, label=f"Threshold {threshold:.1f}")
    axis.set_yticks(positions, labels=[f"Flow {index + 1}" for index in range(count)])
    axis.invert_yaxis()
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Xác suất ATTACK")
    axis.set_title("Xác suất dự đoán trên mẫu validation")
    axis.legend(loc="lower right")
    figure.tight_layout()
    return figure


def plot_random_vs_source_holdout(comparison: pd.DataFrame) -> Figure:
    """So sánh Recall, F1 và MCC giữa random test và source-holdout."""
    required = {"evaluation", "recall_attack", "f1_attack", "matthews_corrcoef"}
    if not required.issubset(comparison.columns):
        raise ValueError("Bảng so sánh thiếu cột metric bắt buộc.")
    metrics = ["recall_attack", "f1_attack", "matthews_corrcoef"]
    labels = ["Recall", "F1", "MCC"]
    x = np.arange(len(metrics))
    width = 0.34
    figure, axis = plt.subplots(figsize=(7.6, 4.4))
    for index, row in comparison.reset_index(drop=True).iterrows():
        offset = (index - (len(comparison) - 1) / 2) * width
        bars = axis.bar(
            x + offset,
            [float(row[metric]) for metric in metrics],
            width,
            label=str(row["evaluation"]),
        )
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    axis.set_xticks(x, labels=labels)
    axis.set_ylim(0.0, 1.08)
    axis.set_ylabel("Giá trị metric")
    axis.set_title("Random final test và source-holdout micro")
    axis.legend()
    figure.tight_layout()
    return figure


def plot_label_detection_rates(per_label: pd.DataFrame) -> Figure:
    """Vẽ detection rate theo attack label từ báo cáo có sẵn."""
    required = {"Label", "rows", "attack_detection_rate"}
    if not required.issubset(per_label.columns):
        raise ValueError("Báo cáo per-label thiếu cột bắt buộc.")
    attacks = per_label.loc[per_label["attack_detection_rate"].notna()].copy()
    attacks = attacks.sort_values("attack_detection_rate", ascending=True)
    figure, axis = plt.subplots(figsize=(8.2, max(4.2, len(attacks) * 0.34)))
    axis.barh(attacks["Label"], attacks["attack_detection_rate"], color="#4f748c")
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Detection rate")
    axis.set_title("Detection rate theo attack label trên final locked test")
    figure.tight_layout()
    return figure


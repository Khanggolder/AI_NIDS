"""Ứng dụng Streamlit demo offline cho project AI_NIDS."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.demo.demo_charts import (
    plot_attack_probabilities,
    plot_demo_confusion_matrix,
    plot_label_detection_rates,
    plot_random_vs_source_holdout,
)
from src.demo.demo_data import load_validation_sample, validation_labels
from src.demo.demo_model import DemoModelBundle, load_demo_model, predict_flows
from src.demo.demo_utils import (
    DemoArtifactError,
    format_number,
    friendly_source_name,
    project_path,
    read_csv_report,
    read_feature_columns,
    read_json_artifact,
    show_image_or_warning,
    show_technical_error,
)


FEATURE_PATH = project_path("reports", "final_feature_columns.txt")
SPLIT_SUMMARY_PATH = project_path("reports", "split_summary.csv")
SPLIT_LABEL_PATH = project_path("reports", "split_label_distribution.csv")
CLEANING_SUMMARY_PATH = project_path("reports", "dataset_cleaning_summary.csv")
MODEL_PATH = project_path("models", "hist_gradient_boosting_baseline.joblib")
MODEL_METADATA_PATH = project_path(
    "models", "hist_gradient_boosting_baseline_metadata.json"
)
FINAL_REPORT_DIRECTORY = project_path("reports", "final_test")
HOLDOUT_REPORT_DIRECTORY = project_path("reports", "source_holdout")
REPORT_FIGURE_DIRECTORY = project_path("docs", "report", "figures")


def _metric_value(frame: pd.DataFrame, name: str) -> float:
    """Lấy một metric duy nhất từ dataset_cleaning_summary.csv."""
    required = {"metric", "value"}
    if not required.issubset(frame.columns):
        raise DemoArtifactError("dataset_cleaning_summary.csv thiếu cột metric/value.")
    values = frame.loc[frame["metric"] == name, "value"]
    if len(values) != 1:
        raise DemoArtifactError(f"Không tìm thấy duy nhất metric '{name}'.")
    return float(values.iloc[0])


def _split_row(summary: pd.DataFrame, split: str) -> pd.Series:
    required = {"split", "rows", "benign_rows", "attack_rows"}
    if not required.issubset(summary.columns):
        raise DemoArtifactError("split_summary.csv thiếu cột bắt buộc.")
    rows = summary.loc[summary["split"] == split]
    if len(rows) != 1:
        raise DemoArtifactError(f"Không tìm thấy duy nhất split '{split}'.")
    return rows.iloc[0]


def _load_bundle() -> DemoModelBundle:
    return load_demo_model(
        str(MODEL_PATH), str(MODEL_METADATA_PATH), str(FEATURE_PATH)
    )


def _show_metrics(items: list[tuple[str, Any]], columns: int = 4) -> None:
    """Hiển thị metric cards theo nhiều hàng ổn định."""
    for start in range(0, len(items), columns):
        row_items = items[start : start + columns]
        containers = st.columns(columns)
        for container, (label, value) in zip(containers, row_items):
            container.metric(label, value)


def render_overview_page() -> None:
    """Trang tổng quan pipeline và phạm vi demo."""
    st.header("Tổng quan")
    cleaning = read_csv_report(str(CLEANING_SUMMARY_PATH))
    splits = read_csv_report(str(SPLIT_SUMMARY_PATH))
    metadata = read_json_artifact(str(MODEL_METADATA_PATH))
    features = read_feature_columns(str(FEATURE_PATH))

    cards = [
        ("Raw rows", f"{int(_metric_value(cleaning, 'rows_raw')):,}"),
        (
            "Clean rows",
            f"{int(_metric_value(cleaning, 'rows_final_after_exact_duplicate')):,}",
        ),
        ("Feature count", f"{len(features)}"),
        ("Train rows", f"{int(_split_row(splits, 'train')['rows']):,}"),
        ("Validation rows", f"{int(_split_row(splits, 'validation')['rows']):,}"),
        ("Test rows", f"{int(_split_row(splits, 'test')['rows']):,}"),
        ("Model chính", "HistGradientBoostingClassifier"),
        ("Threshold", format_number(metadata.get("threshold"), 1)),
    ]
    _show_metrics(cards[:6], columns=3)
    _show_metrics(cards[6:], columns=2)

    show_image_or_warning(
        REPORT_FIGURE_DIRECTORY / "logical_ai_nids_pipeline.png",
        "Pipeline logic của AI_NIDS",
    )
    st.subheader("Pipeline thực nghiệm")
    st.code(
        "Raw CSV → Audit → Cleaning → Split → Dummy / SGD / HGB → "
        "Validation → Source-holdout → Final locked test → Reports",
        language=None,
    )

    left, right = st.columns([1, 1.15])
    with left:
        st.subheader("Phạm vi demo")
        st.markdown(
            """
- Demo offline, không thu traffic trực tiếp.
- Không phát sinh tấn công mạng thật.
- Không retrain model hoặc tuning threshold.
- Dự đoán mẫu chỉ dùng validation split.
- Final test chỉ được trình bày từ report đã khóa.
"""
        )
    with right:
        show_image_or_warning(
            REPORT_FIGURE_DIRECTORY / "split_class_distribution.png",
            "Phân bố BENIGN và ATTACK trong ba split",
        )


def _batch_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Tính metric batch và giữ N/A khi metric ATTACK không xác định."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    accuracy = (tn + tp) / len(y_true) if len(y_true) else None
    if len(np.unique(y_true)) < 2:
        precision = recall = f1 = None
    else:
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else None
        )
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def _sample_signature(mode: str, label: str | None, count: int, seed: int) -> tuple[Any, ...]:
    return mode, label if mode == "label" else None, int(count), int(seed)


def _load_sample_for_controls(
    feature_columns: tuple[str, ...],
    mode: str,
    label: str | None,
    count: int,
    seed: int,
) -> pd.DataFrame:
    with st.spinner("Đang chọn mẫu validation theo từng Parquet part..."):
        return load_validation_sample(feature_columns, mode, label, count, seed)


def _show_sample_summary(sample: pd.DataFrame) -> None:
    st.subheader("Mẫu validation đã tải")
    st.metric("Số dòng", f"{len(sample):,}")
    left, right = st.columns(2)
    with left:
        st.caption("Phân bố Label")
        label_counts = sample["Label"].value_counts().rename_axis("Label").reset_index(name="Số dòng")
        st.dataframe(label_counts, hide_index=True, width="stretch")
    with right:
        st.caption("Phân bố SourceFile")
        source_counts = (
            sample["SourceFile"].value_counts().rename_axis("SourceFile").reset_index(name="Số dòng")
        )
        st.dataframe(source_counts, hide_index=True, width="stretch")
    st.caption("Preview metadata, tối đa 10 dòng")
    st.dataframe(
        sample.loc[:, ["Label", "BinaryLabel", "SourceFile"]].head(10),
        hide_index=True,
        width="stretch",
    )
    with st.expander("Xem 69 feature đầu vào"):
        st.dataframe(
            sample.drop(columns=["Label", "BinaryLabel", "SourceFile"]).head(10),
            hide_index=True,
            width="stretch",
        )


def _result_style(row: pd.Series) -> list[str]:
    status = row["Kết quả"]
    colors = {
        "Đúng": "background-color: #e7f1eb; color: #111827",
        "False Positive": "background-color: #f8eedc; color: #111827",
        "False Negative": "background-color: #f5e2e2; color: #111827",
    }
    return [colors.get(status, "") for _ in row]


def _show_prediction_results(
    sample: pd.DataFrame,
    probabilities: np.ndarray,
    predictions: np.ndarray,
    threshold: float,
) -> None:
    truth = sample["BinaryLabel"].to_numpy(dtype=int)
    status = np.where(
        truth == predictions,
        "Đúng",
        np.where((truth == 0) & (predictions == 1), "False Positive", "False Negative"),
    )
    result = pd.DataFrame(
        {
            "STT": np.arange(1, len(sample) + 1),
            "Label thật": sample["Label"].to_numpy(),
            "BinaryLabel thật": truth,
            "Dự đoán": np.where(predictions == 1, "ATTACK", "BENIGN"),
            "Xác suất ATTACK": np.round(probabilities, 6),
            "Kết quả": status,
            "SourceFile": sample["SourceFile"].to_numpy(),
        }
    )
    st.subheader("Kết quả phân loại")
    st.dataframe(
        result.style.apply(_result_style, axis=1),
        hide_index=True,
        width="stretch",
        height=min(520, 38 * len(result) + 40),
    )

    metrics = _batch_metrics(truth, predictions)
    _show_metrics(
        [
            ("Accuracy", format_number(metrics["accuracy"])),
            ("Precision ATTACK", format_number(metrics["precision"])),
            ("Recall ATTACK", format_number(metrics["recall"])),
            ("F1 ATTACK", format_number(metrics["f1"])),
            ("TN", f"{metrics['TN']:,}"),
            ("FP", f"{metrics['FP']:,}"),
            ("FN", f"{metrics['FN']:,}"),
            ("TP", f"{metrics['TP']:,}"),
        ]
    )

    left, right = st.columns([0.8, 1.2])
    with left:
        confusion_figure = plot_demo_confusion_matrix(
            metrics["TN"], metrics["FP"], metrics["FN"], metrics["TP"]
        )
        st.pyplot(confusion_figure, width="stretch")
        plt.close(confusion_figure)
    with right:
        probability_figure = plot_attack_probabilities(
            probabilities, predictions, truth, threshold
        )
        st.pyplot(probability_figure, width="stretch")
        plt.close(probability_figure)
    st.info(
        "Xác suất ATTACK ≥ 0.5 được phân loại là ATTACK; nhỏ hơn 0.5 là BENIGN. "
        "Đây là mẫu validation, không phải final test."
    )


def render_prediction_page() -> None:
    """Trang chọn mẫu và dự đoán flow từ validation."""
    st.header("Demo dự đoán flow")
    labels = validation_labels()
    features = tuple(read_feature_columns(str(FEATURE_PATH)))

    st.subheader("Mẫu demo nhanh")
    preset_columns = st.columns(3)
    presets = [
        ("BENIGN bình thường", "BENIGN"),
        ("DDoS", "DDoS"),
        ("Bot khó phát hiện", "Bot"),
    ]
    for container, (button_text, label) in zip(preset_columns, presets):
        if container.button(button_text, width="stretch"):
            st.session_state["sample_mode"] = "Chọn theo Label"
            st.session_state["sample_label"] = label
            st.session_state["sample_count"] = 20
            st.session_state.pop("demo_sample", None)
            st.session_state.pop("demo_sample_signature", None)
            st.session_state.pop("demo_prediction", None)
    st.caption(
        "Bot được chọn vì báo cáo per-label final test cho thấy đây là nguồn "
        "false negative lớn. Chọn preset rồi nhấn “Phân loại flow”."
    )

    if "sample_mode" not in st.session_state:
        st.session_state["sample_mode"] = "Chọn theo Label"
    if "sample_label" not in st.session_state or st.session_state["sample_label"] not in labels:
        st.session_state["sample_label"] = labels[0]
    if "sample_count" not in st.session_state:
        st.session_state["sample_count"] = 20
    if "sample_seed" not in st.session_state:
        st.session_state["sample_seed"] = 42

    controls = st.columns([1.35, 1.5, 0.8, 0.8])
    mode_text = controls[0].selectbox(
        "Cách lấy mẫu",
        ["Chọn theo Label", "Ngẫu nhiên stratify BENIGN/ATTACK"],
        key="sample_mode",
    )
    selected_label = controls[1].selectbox(
        "Label",
        labels,
        key="sample_label",
        disabled=mode_text != "Chọn theo Label",
    )
    count = int(
        controls[2].number_input(
            "Số flow", min_value=1, max_value=100, step=1, key="sample_count"
        )
    )
    seed = int(
        controls[3].number_input(
            "Seed", min_value=0, max_value=2_147_483_647, step=1, key="sample_seed"
        )
    )
    mode = "label" if mode_text == "Chọn theo Label" else "stratified"
    label = selected_label if mode == "label" else None
    signature = _sample_signature(mode, label, count, seed)

    action_columns = st.columns([1, 1, 3])
    load_clicked = action_columns[0].button(
        "Tải mẫu validation", width="stretch"
    )
    predict_clicked = action_columns[1].button(
        "Phân loại flow", type="primary", width="stretch"
    )

    if load_clicked or predict_clicked:
        try:
            if (
                st.session_state.get("demo_sample_signature") != signature
                or "demo_sample" not in st.session_state
            ):
                sample = _load_sample_for_controls(features, mode, label, count, seed)
                st.session_state["demo_sample"] = sample
                st.session_state["demo_sample_signature"] = signature
                st.session_state.pop("demo_prediction", None)
            else:
                sample = st.session_state["demo_sample"]
            if predict_clicked:
                bundle = _load_bundle()
                probabilities, predictions = predict_flows(bundle, sample)
                st.session_state["demo_prediction"] = (
                    probabilities,
                    predictions,
                    bundle.threshold,
                    signature,
                )
        except Exception as exc:
            show_technical_error("Không thể hoàn tất thao tác với mẫu validation.", exc)

    sample = st.session_state.get("demo_sample")
    if isinstance(sample, pd.DataFrame) and st.session_state.get("demo_sample_signature") == signature:
        _show_sample_summary(sample)
        prediction = st.session_state.get("demo_prediction")
        if prediction is not None and prediction[3] == signature:
            _show_prediction_results(sample, prediction[0], prediction[1], prediction[2])


def render_final_test_page() -> None:
    """Trang chỉ trình bày report final locked test đã có."""
    st.header("Final locked test")
    metrics = read_csv_report(str(FINAL_REPORT_DIRECTORY / "hgb_test_metrics.csv"))
    confusion = read_csv_report(
        str(FINAL_REPORT_DIRECTORY / "hgb_test_confusion_matrix.csv")
    )
    per_label = read_csv_report(
        str(FINAL_REPORT_DIRECTORY / "hgb_test_per_label_metrics.csv")
    )
    comparison = read_csv_report(
        str(FINAL_REPORT_DIRECTORY / "hgb_validation_vs_test.csv")
    )
    if len(metrics) != 1 or len(confusion) != 1:
        raise DemoArtifactError("Report final test phải có đúng một dòng tổng hợp.")
    row = metrics.iloc[0]
    matrix = confusion.iloc[0]

    _show_metrics(
        [
            ("Accuracy", format_number(row["accuracy"])),
            ("Precision", format_number(row["precision_attack"])),
            ("Recall", format_number(row["recall_attack"])),
            ("F1", format_number(row["f1_attack"])),
            ("FPR", format_number(row["false_positive_rate"])),
            ("MCC", format_number(row["matthews_corrcoef"])),
        ],
        columns=3,
    )
    show_image_or_warning(
        REPORT_FIGURE_DIRECTORY / "final_test_confusion_matrix.png",
        "Confusion matrix của final locked test",
    )
    _show_metrics(
        [
            ("TN", f"{int(matrix['TN']):,}"),
            ("FP", f"{int(matrix['FP']):,}"),
            ("FN", f"{int(matrix['FN']):,}"),
            ("TP", f"{int(matrix['TP']):,}"),
        ]
    )

    st.subheader("Kết quả theo Label")
    required = {
        "Label",
        "BinaryLabel",
        "rows",
        "predicted_benign_rows",
        "predicted_attack_rows",
        "attack_detection_rate",
    }
    if not required.issubset(per_label.columns):
        raise DemoArtifactError("Báo cáo final test per-label thiếu cột bắt buộc.")
    display = per_label.copy()
    display["__benign_first"] = (display["Label"] != "BENIGN").astype(int)
    display = display.sort_values(
        ["__benign_first", "rows"], ascending=[True, False]
    )
    display = display.rename(
        columns={
            "Label": "Nhãn",
            "rows": "Số dòng",
            "predicted_attack_rows": "Dự đoán ATTACK",
            "predicted_benign_rows": "Dự đoán BENIGN",
            "attack_detection_rate": "Tỷ lệ phát hiện",
        }
    )
    display["Tỷ lệ phát hiện"] = display["Tỷ lệ phát hiện"].map(
        lambda value: "N/A" if pd.isna(value) else f"{float(value):.6f}"
    )
    st.dataframe(
        display.loc[
            :, ["Nhãn", "Số dòng", "Dự đoán ATTACK", "Dự đoán BENIGN", "Tỷ lệ phát hiện"]
        ],
        hide_index=True,
        width="stretch",
    )
    with st.expander("Biểu đồ detection rate theo attack label"):
        figure = plot_label_detection_rates(per_label)
        st.pyplot(figure, width="stretch")
        plt.close(figure)

    st.warning(
        "Bot có 78 false negative trên 311 dòng. Infiltration chỉ có 6 dòng, "
        "Heartbleed 2 dòng và SQL Injection 3 dòng; không nên kết luận mạnh với "
        "các nhãn có ít mẫu."
    )
    if comparison.empty:
        raise DemoArtifactError("Báo cáo so sánh validation và test bị rỗng.")
    show_image_or_warning(
        REPORT_FIGURE_DIRECTORY / "validation_vs_final_test.png",
        "So sánh validation và final locked test",
    )
    st.subheader("Vì sao không chạy lại final test?")
    st.markdown(
        """
- Model và threshold đã được khóa trước test.
- Test chỉ dùng để đánh giá cuối cùng.
- Không chạy lại hoặc tuning theo kết quả test.
- Trang demo này chỉ đọc report đã tạo.
"""
    )


def render_source_holdout_page() -> None:
    """Trang trình bày kết quả source-holdout từ report."""
    st.header("Source-holdout")
    folds = read_csv_report(
        str(HOLDOUT_REPORT_DIRECTORY / "source_holdout_fold_summary.csv")
    )
    aggregate = read_csv_report(
        str(HOLDOUT_REPORT_DIRECTORY / "source_holdout_aggregate_metrics.csv")
    )
    unseen = read_csv_report(
        str(HOLDOUT_REPORT_DIRECTORY / "unseen_attack_detection_summary.csv")
    )
    random_comparison = read_csv_report(
        str(HOLDOUT_REPORT_DIRECTORY / "random_vs_source_holdout_comparison.csv")
    )
    if len(aggregate) != 1:
        raise DemoArtifactError("Aggregate source-holdout phải có đúng một dòng.")
    row = aggregate.iloc[0]
    _show_metrics(
        [
            ("Micro Precision", format_number(row["micro_precision_attack"])),
            ("Micro Recall", format_number(row["micro_recall_attack"])),
            ("Micro F1", format_number(row["micro_f1_attack"])),
            ("Micro FPR", format_number(row["micro_false_positive_rate"])),
            ("Micro MCC", format_number(row["micro_matthews_corrcoef"])),
        ],
        columns=5,
    )
    show_image_or_warning(
        HOLDOUT_REPORT_DIRECTORY / "figures" / "source_holdout_fold_recall_fpr.png",
        "Recall và false positive rate theo source-holdout fold",
    )

    st.subheader("Kết quả 8 fold")
    fold_display = folds.copy()
    fold_display["Source"] = fold_display["holdout_source"].map(friendly_source_name)
    selected = fold_display.loc[
        :,
        [
            "fold_index",
            "Source",
            "holdout_rows",
            "holdout_attack_rows",
            "precision_attack",
            "recall_attack",
            "f1_attack",
            "false_positive_rate",
            "matthews_corrcoef",
            "FP",
            "FN",
        ],
    ].rename(
        columns={
            "fold_index": "Fold",
            "holdout_rows": "Rows",
            "holdout_attack_rows": "Attack rows",
            "precision_attack": "Precision",
            "recall_attack": "Recall",
            "f1_attack": "F1",
            "false_positive_rate": "FPR",
            "matthews_corrcoef": "MCC",
        }
    )
    metric_columns = ["Precision", "Recall", "F1", "FPR", "MCC"]
    for column in metric_columns:
        selected[column] = selected[column].map(
            lambda value: "N/A" if pd.isna(value) else f"{float(value):.4f}"
        )
    st.dataframe(selected, hide_index=True, width="stretch")
    st.caption("Fold Monday chỉ có BENIGN nên các metric ATTACK được hiển thị N/A.")

    show_image_or_warning(
        HOLDOUT_REPORT_DIRECTORY / "figures" / "unseen_attack_detection_by_label.png",
        "Detection rate của attack label chưa xuất hiện trong training của từng fold",
    )
    st.subheader("Unseen attack label")
    unseen_display = unseen.rename(
        columns={
            "fold_index": "Fold",
            "holdout_source": "SourceFile",
            "Label": "Nhãn",
            "rows": "Số dòng",
            "detected_rows": "Phát hiện",
            "missed_rows": "Bỏ sót",
            "detection_rate": "Tỷ lệ phát hiện",
        }
    )
    unseen_display["SourceFile"] = unseen_display["SourceFile"].map(friendly_source_name)
    unseen_display["Tỷ lệ phát hiện"] = unseen_display["Tỷ lệ phát hiện"].map(
        lambda value: f"{float(value):.6f}"
    )
    st.dataframe(unseen_display, hide_index=True, width="stretch")

    st.subheader("Random final test và source-holdout")
    final_metrics = read_csv_report(
        str(FINAL_REPORT_DIRECTORY / "hgb_test_metrics.csv")
    ).iloc[0]
    source_row = random_comparison.loc[
        random_comparison["evaluation"] == "source_holdout_micro"
    ]
    if len(source_row) != 1:
        raise DemoArtifactError("Không tìm thấy source_holdout_micro trong report so sánh.")
    source_row = source_row.iloc[0]
    chart_data = pd.DataFrame(
        [
            {
                "evaluation": "Random final test",
                "recall_attack": final_metrics["recall_attack"],
                "f1_attack": final_metrics["f1_attack"],
                "matthews_corrcoef": final_metrics["matthews_corrcoef"],
            },
            {
                "evaluation": "Source-holdout micro",
                "recall_attack": source_row["recall_attack"],
                "f1_attack": source_row["f1_attack"],
                "matthews_corrcoef": source_row["matthews_corrcoef"],
            },
        ]
    )
    figure = plot_random_vs_source_holdout(chart_data)
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    st.info("Random split và source-holdout trả lời hai câu hỏi khác nhau.")
    st.markdown(
        """
- Mỗi fold giữ lại toàn bộ một SourceFile khỏi training và huấn luyện một model riêng.
- Attack label trong source holdout có thể chưa xuất hiện trong training của fold.
- Đây không phải final test và không phải bằng chứng zero-day detection hoàn chỉnh.
"""
    )


def render_limitations_page() -> None:
    """Trang giới hạn và hướng phát triển, không mô tả đề xuất như đã triển khai."""
    st.header("Giới hạn và hướng phát triển")
    left, right = st.columns(2)
    with left:
        st.subheader("Giới hạn hiện tại")
        st.markdown(
            """
- Chỉ dùng CICIDS2017, chưa đánh giá dataset ngoài.
- Chưa thu live traffic hoặc có flow collector realtime.
- Random split chia sẻ phân bố nguồn.
- Source-holdout cho recall thấp ở nhiều nguồn.
- Một số attack label có rất ít mẫu.
- Chưa có dashboard hoặc SIEM thật.
- Threshold 0.5 chưa chắc phù hợp mọi môi trường.
"""
        )
    with right:
        st.subheader("Hướng phát triển")
        st.markdown(
            """
- Đánh giá dataset ngoài và day/source split nghiêm ngặt hơn.
- Xây online feature extraction trong môi trường được phép.
- Theo dõi drift và quản trị threshold.
- Bổ sung human-in-the-loop, SIEM và dashboard.
- Version hóa model, metadata và feature contract.
- Đánh giá traffic thực với quy trình an toàn, có phê duyệt.
"""
        )
    show_image_or_warning(
        REPORT_FIGURE_DIRECTORY / "proposed_realtime_nids_architecture.png",
        "Kiến trúc đề xuất – chưa triển khai thời gian thực",
    )
    st.caption("Kiến trúc đề xuất – chưa triển khai thời gian thực.")


def main() -> None:
    """Điểm vào của ứng dụng Streamlit."""
    st.set_page_config(
        page_title="AI-NIDS Demo",
        page_icon="🛡️",
        layout="wide",
    )
    st.title("AI-NIDS Demo")
    st.caption("Phân loại lưu lượng mạng BENIGN và ATTACK trên CICIDS2017")

    page = st.sidebar.radio(
        "Trang",
        [
            "Tổng quan",
            "Demo dự đoán flow",
            "Final locked test",
            "Source-holdout",
            "Giới hạn và hướng phát triển",
        ],
    )
    renderers = {
        "Tổng quan": render_overview_page,
        "Demo dự đoán flow": render_prediction_page,
        "Final locked test": render_final_test_page,
        "Source-holdout": render_source_holdout_page,
        "Giới hạn và hướng phát triển": render_limitations_page,
    }
    try:
        renderers[page]()
    except Exception as exc:
        show_technical_error("Không thể hiển thị trang do artifact đầu vào không hợp lệ.", exc)


if __name__ == "__main__":
    main()

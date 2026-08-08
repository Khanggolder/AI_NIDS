# KIỂM TRA CHẤT LƯỢNG BẢN NHÁP BÁO CÁO AI_NIDS

## 1. Phạm vi và phương pháp

- Tệp được kiểm tra: `docs/report/full_report_draft.md`.
- Số từ được đếm bằng một phương pháp duy nhất: regex Unicode `\b\w+\b` trên toàn bộ Markdown, đọc UTF-8.
- Bảng được đếm khi một dòng header Markdown được theo ngay bởi dòng phân cách `| --- |`.
- Hình được đếm từ cú pháp Markdown `![alt](path)`; đường dẫn được resolve tương đối từ `docs/report/`.
- Metric được đối chiếu trực tiếp với CSV/JSON artifact, làm tròn sáu chữ số thập phân khi trình bày trong báo cáo.
- Không đọc Parquet, không load joblib, không train hoặc predict trong lần kiểm tra này.

## 2. Kết quả cấu trúc

| Hạng mục | Kết quả | Trạng thái |
| --- | ---: | --- |
| Tổng số từ | 10,631 | PASS, trong mục tiêu 9,000-11,000 |
| Tổng số bảng | 13 | PASS, trong mục tiêu 13-15 |
| Tổng số lần tham chiếu hình | 10 | PASS |
| Tổng số file hình duy nhất được tham chiếu | 10 | PASS |
| Chú thích ngay dưới hình | 10/10 | PASS |
| Hình bị tham chiếu lặp | 0 | PASS |
| Hình được tham chiếu nhưng không tồn tại | 0 | PASS |
| Hình trong `docs/report/figures` không được tham chiếu | 0 | PASS |
| TODO hoặc placeholder | 0 | PASS |

Năm hình artifact có sẵn trong `reports/` nhưng không được tham chiếu trong bản nháp hiện tại:

- `reports/figures/sgd_threshold_fpr_recall.png`
- `reports/figures/sgd_threshold_low_range.png`
- `reports/figures/sgd_threshold_precision_recall_f1.png`
- `reports/figures/validation_model_errors_comparison.png`
- `reports/source_holdout/figures/source_holdout_error_counts.png`

Các hình này không bị thiếu; chúng được chủ động để ngoài thân bài vì bảng threshold và các hình so sánh đã chọn cung cấp bằng chứng cốt lõi, tránh lặp nội dung. Sáu hình trong `docs/report/figures` đều được tham chiếu đúng một lần và có metadata DPI xấp xỉ 240.

## 3. Validation comparison

Nguồn: `reports/baseline_validation_metrics.csv`, `reports/validation_model_comparison.csv` và `reports/hgb_validation_metrics.csv`.

| Model | Accuracy | Precision | Recall | F1 | Specificity | FPR | FNR | ROC-AUC | AP | MCC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy majority | 0.831175 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 1.000000 | 0.500000 | 0.168825 | 0.000000 | 313,746 | 0 | 63,727 | 0 |
| SGD Logistic, threshold 0.5 | 0.926230 | 0.975157 | 0.577761 | 0.725612 | 0.997010 | 0.002990 | 0.422239 | 0.960729 | 0.882996 | 0.717612 | 312,808 | 938 | 26,908 | 36,819 |
| SGD Logistic, threshold 0.028 | 0.930210 | 0.776081 | 0.824501 | 0.799559 | 0.951681 | 0.048319 | 0.175499 | 0.960729 | 0.882996 | 0.757863 | 298,586 | 15,160 | 11,184 | 52,543 |
| HGB, threshold 0.5 | 0.999375 | 0.997664 | 0.998635 | 0.998149 | 0.999525 | 0.000475 | 0.001365 | 0.999974 | 0.999915 | 0.997773 | 313,597 | 149 | 87 | 63,640 |

Kiểm tra confusion matrix: tổng TN+FP+FN+TP của cả bốn dòng đều bằng 377,473 validation rows. Quality check trước từng bỏ sót các metric SGD; sau sửa, toàn bộ metric Dummy, SGD 0.5, SGD 0.028 và HGB đã được đối chiếu trực tiếp với CSV.

Năm giá trị sai cũ được nêu trong yêu cầu đã được tìm trên toàn bộ draft; không giá trị nào còn xuất hiện.

## 4. Source-holdout aggregate

Nguồn: `reports/source_holdout/source_holdout_aggregate_metrics.csv`.

| Metric | Giá trị |
| --- | ---: |
| TN / FP / FN / TP | 1,447,833 / 16,313 / 236,342 / 61,054 |
| Micro Accuracy | 0.856572 |
| Micro Precision ATTACK | 0.789148 |
| Micro Recall ATTACK | 0.205295 |
| Micro F1 ATTACK | 0.325827 |
| Micro FPR | 0.011142 |
| Micro MCC | 0.354923 |
| Macro Recall ATTACK | 0.212075 |
| Macro F1 ATTACK | 0.246108 |

Tổng holdout rows là 1,761,542, bằng toàn bộ train split. Bảng 8 fold trong draft khớp số Rows, Attack rows, Precision, Recall, F1, FPR, MCC, FP và FN của `source_holdout_fold_summary.csv`. Fold Monday giữ N/A cho metric ATTACK vì không có ATTACK thật.

## 5. Final locked test

Nguồn: `reports/final_test/hgb_validation_vs_test.csv`, `hgb_test_confusion_matrix.csv` và `hgb_test_metadata.json`.

| Metric | Giá trị |
| --- | ---: |
| Rows | 377,474 |
| Accuracy | 0.999396 |
| Precision ATTACK | 0.998055 |
| Recall ATTACK | 0.998368 |
| F1 ATTACK | 0.998211 |
| Specificity | 0.999605 |
| FPR | 0.000395 |
| FNR | 0.001632 |
| ROC-AUC | 0.999991 |
| Average Precision | 0.999952 |
| MCC | 0.997848 |
| TN / FP / FN / TP | 313,622 / 124 / 104 / 63,624 |

Confusion matrix có tổng 377,474, khớp test rows. Metadata trong draft có đủ các cờ: threshold khóa trước test; test không dùng cho training, early stopping, threshold selection hoặc model selection; validation không dùng cho training; model không retrain sau test; feature_count=69; threshold=0.5; model_n_iter=184.

## 6. Bảng thiết kế và rủi ro

- Ma trận rủi ro có đúng 9 cột: Tài sản, Mối đe dọa, Lỗ hổng, Hậu quả, Khả năng xảy ra, Mức ảnh hưởng, Mức rủi ro, Biện pháp kiểm soát, Minh chứng.
- Mức rủi ro chỉ dùng Thấp, Trung bình hoặc Cao; các dòng hiện tại dùng Trung bình/Cao theo bằng chứng.
- Biện pháp kiểm soát phân biệt rõ nhãn **Đã có** và **Đề xuất**.
- Bảng ba kịch bản có đủ thiết lập, dữ liệu, nguy cơ kiểm tra, biện pháp kiểm soát, metric, minh chứng trước, minh chứng sau, acceptance criteria và hạn chế.
- Ba kịch bản lần lượt bao phủ BENIGN bình thường, lưu lượng ATTACK và distribution shift/source-holdout.

## 7. Nguồn và tính hoàn chỉnh

- Tất cả nguồn `[1]` đến `[8]` đều xuất hiện trong nội dung và có mục tương ứng trong danh mục tài liệu tham khảo.
- Không có TODO, placeholder hoặc đường dẫn hình hỏng.
- Không còn tham chiếu lặp `split_class_distribution.png`.
- Các hình được đánh số nhất quán theo Chương 2 và Chương 4.
- Bản nháp không tuyên bố đã triển khai NIDS thời gian thực, không diễn giải source-holdout như bằng chứng zero-day hoàn chỉnh, và không dùng final test như dữ liệu tuning.

## 8. Cảnh báo còn lại

- Đây vẫn là bản nháp Markdown; phân trang, mục lục tự động, cỡ chữ, header/footer và chất lượng in cần được kiểm tra khi chuyển sang Word/PDF.
- Bảng 8 fold, unseen attack và bảng ba kịch bản khá rộng; khi dàn trang có thể cần landscape hoặc chuyển bảng chi tiết sang phụ lục mà không đổi số liệu.
- Năm hình artifact không tham chiếu được liệt kê ở Mục 2; đây là lựa chọn biên tập, không phải file thiếu.
- Source-holdout và final locked test có thiết kế khác nhau, nên chỉ được so sánh để chỉ ra giới hạn, không gộp metric.


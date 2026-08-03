# Đánh giá cuối cùng HGB trên test split

## 1. Mục tiêu

- Test chỉ được mở sau khi model, feature order và threshold đã khóa.
- Test không dùng cho training, tuning hoặc model selection.
- Threshold đánh giá cố định là 0.5.

## 2. Cấu hình đã khóa

| Mục | Giá trị |
| --- | --- |
| Model artifact | models\hist_gradient_boosting_baseline.joblib |
| Train sample | 500.000 dòng stratified từ train split |
| Feature | 69 feature theo final_feature_columns.txt |
| Threshold | 0.5 |
| Internal early stopping | 10% nội bộ của train sample |
| n_iter_ | 184 |
| Scaler | Không có |

Cấu hình HGB đã khóa: `loss='log_loss', learning_rate=0.1, max_iter=200, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15, random_state=42`.

## 3. Kết quả tổng thể

| Metric | Giá trị |
| --- | --- |
| Rows | 377,474 |
| Accuracy | 0.999396 |
| Precision | 0.998055 |
| Recall | 0.998368 |
| F1 | 0.998211 |
| Specificity | 0.999605 |
| FPR | 0.000395 |
| FNR | 0.001632 |
| ROC-AUC | 0.999991 |
| Average Precision | 0.999952 |
| MCC | 0.997848 |
| TN | 313,622 |
| FP | 124 |
| FN | 104 |
| TP | 63,624 |

## 4. Kết quả theo loại lưu lượng

| Label | Rows | Detected as ATTACK | Predicted as BENIGN | Detection rate |
| --- | --- | --- | --- | --- |
| BENIGN | 313,746 | 124 | 313,622 | BENIGN FPR=0.000395 |
| DoS Hulk | 25,808 | 25,802 | 6 | 0.999768 |
| DDoS | 19,163 | 19,159 | 4 | 0.999791 |
| PortScan | 13,525 | 13,523 | 2 | 0.999852 |
| DoS GoldenEye | 1,597 | 1,596 | 1 | 0.999374 |
| FTP-Patator | 883 | 882 | 1 | 0.998867 |
| DoS slowloris | 822 | 820 | 2 | 0.997567 |
| DoS Slowhttptest | 775 | 771 | 4 | 0.994839 |
| SSH-Patator | 498 | 498 | 0 | 1.000000 |
| Bot | 311 | 233 | 78 | 0.749196 |
| Web Attack - Brute Force | 228 | 228 | 0 | 1.000000 |
| Web Attack - XSS | 107 | 105 | 2 | 0.981308 |
| Infiltration | 6 | 2 | 4 | 0.333333 |
| Web Attack - Sql Injection | 3 | 3 | 0 | 1.000000 |
| Heartbleed | 2 | 2 | 0 | 1.000000 |

Các label có rất ít mẫu cần được đọc thận trọng, không nên diễn giải quá mạnh.

## 5. So sánh validation và test

| Evaluation | Rows | Accuracy | Precision | Recall | F1 | FPR | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random_stratified_validation | 377,473 | 0.999375 | 0.997664 | 0.998635 | 0.998149 | 0.000475 | 0.997773 |
| final_locked_test | 377,474 | 0.999396 | 0.998055 | 0.998368 | 0.998211 | 0.000395 | 0.997848 |

Validation và test cùng dùng chiến lược random stratified split. Test chưa được sử dụng trước lần đánh giá này, và kết quả test không được dùng để sửa model hoặc threshold.

## 6. Liên hệ với source-holdout

Random test đánh giá khả năng phân loại trong cùng cơ chế chia ngẫu nhiên. Source-holdout là tình huống khó hơn vì loại toàn bộ một SourceFile khỏi training của từng fold. Vì vậy, kết quả test cao không phủ nhận các giới hạn đã thấy trong source-holdout. Không gọi kết quả này là zero-day detection hoàn chỉnh.

## 7. Hạn chế

- Chỉ sử dụng CICIDS2017.
- Random stratified test vẫn chia sẻ phân bố nguồn với train.
- Một số pattern hoặc duplicate gần giống có thể tồn tại giữa các split dù exact duplicate/conflict đã được loại trước split.
- Threshold 0.5 được khóa trước test nhưng chưa chắc phù hợp mọi môi trường.
- Chưa đánh giá dataset ngoài.
- Chưa đánh giá traffic trực tiếp.
- Test chỉ được dùng một lần và không được dùng để tuning sau đó.

## 8. Kết luận

Trên test split random stratified, HGB baseline đạt kết quả phân loại rất cao ở threshold 0.5. Kết quả này nên được đặt cạnh source-holdout, nơi hiệu quả giảm mạnh ở một số nguồn và loại tấn công. Vì vậy, báo cáo này chỉ phản ánh hiệu năng trên test split chính thức của CICIDS2017, không chứng minh mô hình sẵn sàng triển khai thực tế, không khẳng định phát hiện mọi tấn công, và không chứng minh zero-day detection.


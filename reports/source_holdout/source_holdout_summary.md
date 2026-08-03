# Đánh giá HGB theo SourceFile holdout

## 1. Mục tiêu

- Mỗi fold loại toàn bộ một SourceFile khỏi training.
- Holdout không dùng để tuning, early stopping hoặc chọn threshold.
- Threshold đánh giá cố định là 0.5.
- Đây là đánh giá khó hơn random stratified validation vì nguồn holdout không xuất hiện trong training của fold đó.

## 2. Thiết kế thí nghiệm

- Có 8 fold, mỗi fold giữ lại một SourceFile làm holdout.
- Mỗi fold lấy stratified train sample 500.000 dòng từ các SourceFile còn lại.
- Cấu hình HGB giữ nguyên so với baseline.
- Early stopping chỉ dùng 10% nội bộ của train sample.
- SourceFile, Label và BinaryLabel không được dùng làm feature.
- Validation và test chính thức không được sử dụng trong thí nghiệm source-holdout.

## 3. Kết quả từng fold

| Fold | Source | Holdout rows | Attack rows | Precision | Recall | F1 | FPR | MCC | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | DDoS | 155,974 | 89,608 | 0.9993 | 0.6317 | 0.7740 | 0.0006 | 0.6488 | 42 | 33,006 |
| 2 | PortScan | 148,031 | 63,055 | 0.4948 | 0.0060 | 0.0118 | 0.0045 | 0.0100 | 385 | 62,678 |
| 3 | Bot | 126,034 | 1,359 | 0.0000 | 0.0000 | 0.0000 | 0.0002 | -0.0013 | 20 | 1,359 |
| 4 | Monday | 351,409 | 0 | N/A | N/A | N/A | 0.0003 | N/A | 99 | 0 |
| 5 | Infiltration | 171,258 | 25 | 0.0000 | 0.0000 | 0.0000 | 0.0909 | -0.0038 | 15,557 | 25 |
| 6 | WebAttacks | 109,413 | 1,488 | 0.9722 | 0.8239 | 0.8920 | 0.0003 | 0.8937 | 35 | 262 |
| 7 | Patator | 286,935 | 6,450 | 0.0756 | 0.0020 | 0.0039 | 0.0006 | 0.0088 | 159 | 6,437 |
| 8 | Wednesday | 412,488 | 135,411 | 0.9944 | 0.0209 | 0.0410 | 0.0001 | 0.1184 | 16 | 132,575 |

Với fold Monday, các metric liên quan đến lớp ATTACK được ghi N/A vì holdout chỉ có BENIGN.

## 4. Khả năng phát hiện từng loại tấn công chưa từng thấy

| Label | Rows | Detected | Missed | Detection rate |
| --- | --- | --- | --- | --- |
| Web Attack - XSS | 448 | 397 | 51 | 0.8862 |
| Web Attack - Brute Force | 1,028 | 826 | 202 | 0.8035 |
| DDoS | 89,608 | 56,602 | 33,006 | 0.6317 |
| Web Attack - Sql Injection | 12 | 3 | 9 | 0.2500 |
| DoS GoldenEye | 7,224 | 679 | 6,545 | 0.0940 |
| DoS Hulk | 120,769 | 2,139 | 118,630 | 0.0177 |
| PortScan | 63,055 | 377 | 62,678 | 0.0060 |
| SSH-Patator | 2,259 | 12 | 2,247 | 0.0053 |
| DoS slowloris | 3,728 | 15 | 3,713 | 0.0040 |
| DoS Slowhttptest | 3,685 | 3 | 3,682 | 0.0008 |
| FTP-Patator | 4,191 | 1 | 4,190 | 0.0002 |
| Bot | 1,359 | 0 | 1,359 | 0.0000 |
| Infiltration | 25 | 0 | 25 | 0.0000 |
| Heartbleed | 5 | 0 | 5 | 0.0000 |

Các nhãn có rất ít dòng như Heartbleed hoặc Web Attack - Sql Injection cần được đọc cùng sample size, không nên diễn giải quá chắc.

## 5. Kết quả tổng hợp

- Tổng confusion matrix: TN=1,447,833, FP=16,313, FN=236,342, TP=61,054.
- Micro Precision=0.7891, Recall=0.2053, F1=0.3258, FPR=0.0111, MCC=0.3549.
- Macro Recall trên 7 mixed folds=0.2121, Macro F1=0.2461.
- Tổng attack phát hiện đúng=61,054, bỏ sót=236,342.
- Tổng false positive=16,313.

## 6. So sánh với random stratified validation

| Evaluation | Rows | Accuracy | Precision | Recall | F1 | FPR | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random_stratified_validation | 377,473 | 0.9994 | 0.9977 | 0.9986 | 0.9981 | 0.0005 | 0.9978 |
| source_holdout_micro | 1,761,542 | 0.8566 | 0.7891 | 0.2053 | 0.3258 | 0.0111 | 0.3549 |

- Random validation đạt cao không có nghĩa model phát hiện tốt tấn công chưa từng thấy.
- Random validation giữ cùng phân bố nguồn giữa train và validation.
- Source-holdout loại toàn bộ SourceFile khỏi training.
- Đây không phải hai lần đánh giá hoàn toàn đồng nhất; chênh lệch phản ánh độ khó khác nhau, không chỉ bản thân model.
- Không gọi đây là zero-day detection hoàn chỉnh. Có thể xem là mô phỏng phát hiện attack label chưa xuất hiện trong training của từng fold.

## 7. Hạn chế

- SourceFile-level holdout chưa hoàn toàn là day-level holdout.
- Một số ngày có nhiều SourceFile.
- Mỗi fold huấn luyện một model khác nhau.
- Một số attack label có rất ít mẫu.
- Chỉ sử dụng CICIDS2017.
- Threshold cố định 0.5 chưa chắc tối ưu cho nguồn mới.
- Không tuning threshold bằng holdout để tránh leakage.
- Chưa đánh giá test split chính thức.
- Chưa đánh giá dữ liệu mạng thực tế hoặc dataset ngoài.

## 8. Kết luận

HGB rất mạnh trên random validation, nhưng hiệu quả giảm rõ ở một số source-holdout. Mức tổng quát hóa phụ thuộc mạnh vào loại tấn công. Kết quả source-holdout hữu ích để chỉ ra giới hạn của model trong bối cảnh khác nguồn, nhưng chưa chứng minh khả năng triển khai thực tế.

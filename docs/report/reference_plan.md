# Kế hoạch tài liệu tham khảo cho báo cáo AI_NIDS

## 1. Nguyên tắc sử dụng nguồn

- Tài liệu học thuật dùng cho khái niệm, lý thuyết và nhận định khoa học.
- Tài liệu chính thức của scikit-learn dùng để mô tả implementation thực tế.
- Source code và report nội bộ chỉ dùng để chứng minh project đã làm gì.
- Không dùng source code nội bộ thay cho tài liệu học thuật.
- Không sao chép nguyên văn đoạn dài.
- Mỗi nhận định quan trọng phải có nguồn phù hợp.
- Sử dụng cách trích dẫn IEEE [1], [2], [3]...

## 2. Danh sách nguồn đã chốt

### [1]

K. Scarfone and P. Mell, *Guide to Intrusion Detection and Prevention Systems (IDPS)*, NIST Special Publication 800-94, National Institute of Standards and Technology, 2007. DOI: 10.6028/NIST.SP.800-94

Loại nguồn: Tài liệu tiêu chuẩn/hướng dẫn chính thức.

Dùng cho:
- Khái niệm IDS, IPS và IDPS.
- Network-based intrusion detection.
- Vai trò giám sát, cảnh báo và quản trị IDPS.
- Chương 1 và kiến trúc NIDS đề xuất.

Không dùng để:
- Chứng minh model AI_NIDS hiện tại đã triển khai realtime.

### [2]

I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” *Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP)*, 2018.

Loại nguồn: Bài báo dataset và trang dataset chính thức của Canadian Institute for Cybersecurity, University of New Brunswick.

Dùng cho:
- Nguồn gốc CICIDS2017.
- Môi trường tạo traffic.
- Các nhóm attack.
- CICFlowMeter và network-flow features.
- Hạn chế khi chỉ sử dụng một dataset.

Không lấy quy mô dữ liệu sau cleaning từ bài báo này. Quy mô sau cleaning phải lấy từ report nội bộ của project.

### [3]

J. H. Friedman, “Greedy Function Approximation: A Gradient Boosting Machine,” *The Annals of Statistics*, 2001. DOI: 10.1214/aos/1013203451

Loại nguồn: Bài báo nền tảng.

Dùng cho:
- Nguyên lý Gradient Boosting.
- Mô hình cộng dồn theo từng giai đoạn.
- Tối ưu hàm mất mát bằng các weak learners.

Không khẳng định HistGradientBoostingClassifier của scikit-learn giống hoàn toàn mọi chi tiết implementation trong bài báo.

### [4]

Scikit-learn Developers, “SGDClassifier,” scikit-learn 1.9 documentation.

Loại nguồn: Tài liệu kỹ thuật chính thức.

Dùng cho:
- SGDClassifier.
- `loss="log_loss"` tương ứng logistic regression.
- `partial_fit` và huấn luyện out-of-core.
- Ý nghĩa chuẩn hóa feature đối với mô hình SGD.

Không dùng làm nguồn duy nhất cho toàn bộ lý thuyết Logistic Regression.

### [5]

Scikit-learn Developers, “HistGradientBoostingClassifier,” scikit-learn 1.9 documentation.

Loại nguồn: Tài liệu kỹ thuật chính thức.

Dùng cho:
- HistGradientBoostingClassifier.
- Các tham số `max_iter`, `learning_rate`, `max_leaf_nodes`.
- `early_stopping`, `validation_fraction` và `n_iter_no_change`.
- `predict_proba`.
- Implementation thực tế của project.

### [6]

Scikit-learn Developers, “Metrics and scoring: quantifying the quality of predictions,” scikit-learn 1.9 documentation.

Loại nguồn: Tài liệu kỹ thuật chính thức.

Dùng cho:
- Confusion matrix.
- Precision, Recall, F1.
- ROC-AUC.
- Average Precision.
- Matthews Correlation Coefficient.

Công thức trong báo cáo phải thống nhất với positive class ATTACK=1.

### [7]

T. Saito and M. Rehmsmeier, “The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets,” *PLOS ONE*, vol. 10, no. 3, 2015. DOI: 10.1371/journal.pone.0118432

Loại nguồn: Bài báo khoa học.

Dùng cho:
- Phân tích Precision-Recall trong bối cảnh mất cân bằng lớp.
- Lý do không chỉ dựa vào Accuracy hoặc ROC-AUC.
- Diễn giải Average Precision.

Không viết rằng PR luôn tốt hơn ROC trong mọi trường hợp. Chỉ nói PR đặc biệt hữu ích khi quan tâm lớp dương và dữ liệu mất cân bằng.

### [8]

D. Chicco and G. Jurman, “The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation,” *BMC Genomics*, vol. 21, article 6, 2020. DOI: 10.1186/s12864-019-6413-7

Loại nguồn: Bài báo khoa học.

Dùng cho:
- Giải thích MCC.
- MCC xét TP, TN, FP và FN.
- Lý do báo cáo MCC bên cạnh Accuracy và F1.

Không viết rằng MCC là metric duy nhất cần sử dụng.

## 3. Bản đồ nguồn theo nội dung

| ID nguồn | Nội dung được hỗ trợ | Mục báo cáo | Loại trích dẫn | Mức độ sử dụng | Ghi chú giới hạn |
| --- | --- | --- | --- | --- | --- |
| [1] | IDS/NIDS | Phần mở đầu, Chương 1, kiến trúc NIDS đề xuất | Khái niệm/tiêu chuẩn | PRIMARY | Không chứng minh project đã realtime. |
| [2] | CICIDS2017 | Chương 1, mô tả dataset | Dataset gốc | PRIMARY | Không lấy số liệu clean/test của project từ nguồn này. |
| [3] | Gradient Boosting | Chương 1, phương pháp HGB | Lý thuyết thuật toán | PRIMARY | Không đồng nhất hoàn toàn với implementation sklearn. |
| [4] | SGDClassifier | Chương 3, baseline SGD Logistic | Implementation | IMPLEMENTATION | Không thay thế toàn bộ lý thuyết Logistic Regression. |
| [3], [5] | HistGradientBoostingClassifier | Chương 1, Chương 3, mô hình HGB | Lý thuyết + implementation | PRIMARY | [5] dùng cho tham số/cách gọi sklearn. |
| [6] | Confusion matrix và metric cơ bản | Chương 1, Chương 4 | Metric kỹ thuật | IMPLEMENTATION | Positive class phải là ATTACK=1. |
| [7] | Precision-Recall và mất cân bằng | Chương 1, Chương 4 | Diễn giải metric | SUPPORTING | Không nói PR luôn tốt hơn ROC. |
| [6], [8] | MCC | Chương 1, Chương 4, Chương 5 | Metric kỹ thuật + bài báo | SUPPORTING | MCC bổ sung cho Accuracy/F1, không phải metric duy nhất. |

## 4. Phân biệt nguồn bên ngoài và nguồn nội bộ

### A. Nguồn bên ngoài

| ID | Nguồn | Vai trò |
| --- | --- | --- |
| [1] | NIST SP 800-94 | Khái niệm và kiến trúc IDS/IDPS. |
| [2] | CICIDS2017 paper/dataset page | Nguồn gốc dataset và traffic/attack groups. |
| [3] | Friedman 2001 | Nền tảng Gradient Boosting. |
| [4] | scikit-learn SGDClassifier | Implementation baseline SGD. |
| [5] | scikit-learn HistGradientBoostingClassifier | Implementation HGB. |
| [6] | scikit-learn metrics | Công thức/ý nghĩa metric triển khai. |
| [7] | Saito and Rehmsmeier 2015 | Precision-Recall cho dữ liệu mất cân bằng. |
| [8] | Chicco and Jurman 2020 | MCC trong đánh giá binary classification. |

### B. Nguồn nội bộ

| Nguồn nội bộ | Vai trò |
| --- | --- |
| `README.md` | Mục tiêu, phạm vi và mô tả project. |
| `src/data/` | Audit, cleaning và split pipeline. |
| `src/models/` | Huấn luyện baseline SGD/HGB. |
| `src/evaluation/` | Validation comparison, source-holdout và final test. |
| `reports/` | Số liệu thực nghiệm, bảng, hình và summary. |
| `models/*metadata*.json` | Metadata model, tham số, feature contract và artifact info. |
| `docs/report/` | Khung báo cáo, inventory và kế hoạch tham khảo. |

Nguồn bên ngoài hỗ trợ kiến thức chung và lý thuyết. Nguồn nội bộ chứng minh các bước và kết quả cụ thể của project. Số liệu của project như 2,516,489 dòng clean, 69 feature, final test hoặc source-holdout phải trích từ artifact nội bộ, không lấy từ bài báo CICIDS2017.

## 5. Kế hoạch sử dụng theo chương

| Chương | Chủ đề | Nguồn bên ngoài | Nguồn nội bộ | Ghi chú |
| --- | --- | --- | --- | --- |
| Phần mở đầu | Lý do chọn đề tài, mục tiêu NIDS | [1], [2] | `README.md` | Dẫn nguồn cho bối cảnh, không phóng đại phạm vi. |
| Chương 1 | IDS/NIDS, CICIDS2017, mô hình và metric | [1]-[8] | `reports/final_feature_columns.txt` | Tài liệu học thuật/kỹ thuật là nguồn chính cho lý thuyết. |
| Chương 2 | Thiết kế lab, pipeline và NIDS đề xuất | [1], [2], [5] | `src/`, `reports/`, `.gitignore` | NIDS realtime chỉ là kiến trúc đề xuất. |
| Chương 3 | Pipeline dữ liệu và mô hình | [3]-[6] | `src/data/`, `src/models/`, `models/*metadata*.json` | Implementation thực tế lấy từ code/metadata. |
| Chương 4 | Kết quả validation, source-holdout và final test | [6]-[8] | `reports/validation_model_comparison.csv`, `reports/source_holdout/`, `reports/final_test/` | Không dùng test cho tuning. |
| Chương 5 | Đánh giá rủi ro, hạn chế, triển khai | [1], [2], [7], [8] | `reports/final_test/`, `reports/source_holdout/` | Source-holdout dùng để nêu hạn chế, không gọi là zero-day hoàn chỉnh. |
| Kết luận | Tổng hợp kết quả và hướng phát triển | [1], [2], [7], [8] | `reports/`, `docs/report/` | Future work dựa trên hạn chế đã quan sát. |

## 6. Danh mục tài liệu tham khảo dạng IEEE

[1] K. Scarfone and P. Mell, *Guide to Intrusion Detection and Prevention Systems (IDPS)*, NIST Special Publication 800-94, National Institute of Standards and Technology, 2007. DOI: 10.6028/NIST.SP.800-94.

[2] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” in *Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP)*, 2018.

[3] J. H. Friedman, “Greedy Function Approximation: A Gradient Boosting Machine,” *The Annals of Statistics*, 2001. DOI: 10.1214/aos/1013203451.

[4] Scikit-learn Developers, “SGDClassifier,” scikit-learn 1.9 documentation.

[5] Scikit-learn Developers, “HistGradientBoostingClassifier,” scikit-learn 1.9 documentation.

[6] Scikit-learn Developers, “Metrics and scoring: quantifying the quality of predictions,” scikit-learn 1.9 documentation.

[7] T. Saito and M. Rehmsmeier, “The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets,” *PLOS ONE*, vol. 10, no. 3, 2015. DOI: 10.1371/journal.pone.0118432.

[8] D. Chicco and G. Jurman, “The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation,” *BMC Genomics*, vol. 21, article 6, 2020. DOI: 10.1186/s12864-019-6413-7.

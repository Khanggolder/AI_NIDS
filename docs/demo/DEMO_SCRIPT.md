# Kịch bản thuyết trình AI-NIDS Demo (5–7 phút)

## Phút 0–1: Giới thiệu đề tài

“Nhóm em thực hiện đề tài ứng dụng Machine Learning để phân loại network flow thành hai lớp BENIGN và ATTACK trên bộ dữ liệu CICIDS2017. Dữ liệu ban đầu gồm hơn 2,8 triệu dòng từ 8 file CSV. Sau bước audit và làm sạch toàn cục, project còn hơn 2,5 triệu dòng và 69 feature dùng cho mô hình.”

Mở trang **Tổng quan**, chỉ vào sơ đồ pipeline và nói:

“Pipeline đi từ audit dữ liệu, làm sạch, chia train-validation-test, xây các baseline Dummy, SGD Logistic và HistGradientBoosting, rồi đánh giá theo validation, source-holdout và final locked test. Model chính được chọn là HistGradientBoostingClassifier với threshold cố định 0.5. Ứng dụng này chỉ là demo offline, không thu traffic trực tiếp và không huấn luyện lại model.”

## Phút 1–3: Demo dự đoán flow validation

Chuyển sang trang **Demo dự đoán flow**. Bấm preset **BENIGN bình thường**, sau đó bấm **Phân loại flow**.

“Đây là 20 flow được lấy từ validation split. Bảng cho biết nhãn thật, dự đoán, xác suất ATTACK và SourceFile. Nếu xác suất từ 0.5 trở lên, model dự đoán ATTACK; nếu thấp hơn 0.5, model dự đoán BENIGN. Màu nền nhẹ giúp phân biệt dự đoán đúng, false positive và false negative.”

Tiếp tục với preset **DDoS**:

“Ở preset DDoS, em vẫn dùng đúng 69 feature theo thứ tự đã khóa. Ứng dụng chỉ gọi model để suy luận, không thay đổi preprocessing hay threshold. Các metric bên dưới chỉ mô tả batch nhỏ đang xem, không thay thế kết quả đánh giá toàn bộ.”

Chạy preset **Bot khó phát hiện**:

“Bot được chọn vì báo cáo final test theo từng nhãn cho thấy đây là nguồn false negative đáng chú ý. Với mẫu nhỏ, kết quả có thể thay đổi theo seed. Điểm cần quan sát là xác suất của từng flow và vị trí so với đường threshold 0.5.”

## Phút 3–4: Final locked test

Chuyển sang trang **Final locked test**.

“Sau khi model, feature order và threshold đã khóa, project đánh giá một lần trên final test. HGB đạt Accuracy khoảng 0.999396, Precision 0.998055, Recall 0.998368 và F1 0.998211. Confusion matrix có 313.622 true negative, 124 false positive, 104 false negative và 63.624 true positive.”

Chỉ vào confusion matrix:

“True positive là attack được phát hiện đúng. False negative là attack bị bỏ sót, nên có ý nghĩa an ninh quan trọng. False positive là traffic bình thường bị cảnh báo nhầm. Khi xem theo Label, Bot có 78 false negative trên 311 dòng. Một số nhãn như Infiltration, Heartbleed và SQL Injection có rất ít mẫu, vì vậy nhóm em không đưa ra kết luận mạnh từ các tỷ lệ đó.”

“Trang này chỉ đọc report đã khóa. Ứng dụng không chạy lại model trên final test và không điều chỉnh threshold theo kết quả test.”

## Phút 4–6: Source-holdout và distribution shift

Chuyển sang trang **Source-holdout**.

“Random final test và source-holdout trả lời hai câu hỏi khác nhau. Random split đo hiệu năng khi các tập được chia ngẫu nhiên có stratify. Với source-holdout, mỗi fold loại toàn bộ một SourceFile khỏi training và huấn luyện một model riêng trên các nguồn còn lại.”

Chỉ vào bảng 8 fold:

“Kết quả giữa các nguồn chênh lệch rõ. Fold Monday chỉ có BENIGN nên Precision, Recall và F1 cho ATTACK không xác định; tuy vậy fold này vẫn đo được false positive rate. Một số attack label trong holdout chưa từng xuất hiện trong training của fold tương ứng.”

Chỉ vào biểu đồ so sánh:

“Trên random final test, Recall đạt 0.998368 và F1 đạt 0.998211. Trong source-holdout micro, Recall giảm còn khoảng 0.205295 và F1 còn 0.325827. Sự khác biệt này cho thấy rủi ro distribution shift khi nguồn traffic thay đổi. Đây là phép thử giới hạn trong CICIDS2017, không phải bằng chứng phát hiện zero-day hoàn chỉnh.”

## Phút 6–7: Kết luận và hướng phát triển

Chuyển sang trang **Giới hạn và hướng phát triển**.

“Kết quả chính của đề tài là một pipeline thực nghiệm có thể truy vết: dữ liệu được audit và làm sạch, feature contract loại metadata khỏi model, các baseline được so sánh, và final test được khóa trước khi đánh giá. HGB cho hiệu năng rất cao trên random split, nhưng source-holdout chỉ ra giới hạn tổng quát hóa sang nguồn khác.”

“Project hiện mới dùng CICIDS2017, chưa có dataset ngoài, live traffic, online feature extractor hay SIEM thật. Hướng phát triển là đánh giá theo ngày và nguồn nghiêm ngặt hơn, thử dataset ngoài, theo dõi drift, quản trị threshold, version hóa model và xây feature extraction trong môi trường được phép.”

Kết thúc:

“Vì vậy, nhóm em xem đây là nền tảng offline cho bài toán phân loại flow và phân tích sai số. Kiến trúc realtime trên hình là hướng đề xuất, chưa phải chức năng đã triển khai.”


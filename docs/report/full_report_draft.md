# TÊN ĐỀ TÀI

ỨNG DỤNG MACHINE LEARNING TRONG PHÂN LOẠI LƯU LƯỢNG MẠNG BENIGN VÀ ATTACK TRÊN BỘ DỮ LIỆU CICIDS2017

# PHẦN MỞ ĐẦU

## 1. Lý do chọn đề tài

Lưu lượng hợp lệ và độc hại cùng tồn tại với khối lượng lớn, khiến việc kiểm tra thủ công không đáp ứng được yêu cầu giám sát mạng. Tường lửa và luật chữ ký vẫn cần thiết nhưng phụ thuộc vào tri thức đã biết. NIDS bổ sung khả năng quan sát, phân tích và cảnh báo sự kiện đáng ngờ; NIST SP 800-94 mô tả đây là nhóm chức năng cốt lõi của IDPS [1]. Trong phạm vi môn học, đề tài tập trung vào lõi Machine Learning phân loại network flow, không xây một hệ thống thu traffic và phản ứng tự động.

CICIDS2017 được chọn vì có traffic BENIGN, nhiều nhóm tấn công và feature flow tạo bởi CICFlowMeter [2]. Dataset công khai vẫn cần kiểm tra chất lượng: raw data của project có missing, infinity, duplicate, xung đột và nhãn lỗi ký tự. Ngoài ra, cách chia dữ liệu và sử dụng cột định danh có thể tạo leakage. Vì vậy, báo cáo xem pipeline dữ liệu và thiết kế đánh giá là phần quan trọng ngang với mô hình.

## 2. Mục tiêu nghiên cứu

Mục tiêu chính là xây dựng pipeline AI_NIDS phân loại nhị phân BENIGN/ATTACK trên CICIDS2017. Các mục tiêu thành phần gồm: audit 8 CSV; làm sạch toàn cục; tạo feature contract; chia train/validation/test có stratify; xây Dummy, SGD Logistic và HGB; so sánh validation; khảo sát source-holdout; và đánh giá final locked test bằng model, threshold đã khóa.

Ba câu hỏi nghiên cứu được đặt ra. Thứ nhất, dataset còn lại bao nhiêu dòng và feature sau làm sạch. Thứ hai, baseline tuyến tính và phi tuyến khác nhau thế nào trên cùng validation split. Thứ ba, kết quả HGB thay đổi ra sao giữa random stratified split và điều kiện giữ lại từng SourceFile.

## 3. Đối tượng và phạm vi

Đối tượng là các flow trong CICIDS2017. Label chuẩn hóa được giữ để phân tích theo loại tấn công; BinaryLabel ánh xạ BENIGN=0, các label khác=1. Model chỉ nhận 69 feature số. Label, BinaryLabel và SourceFile là metadata, không thuộc vector đầu vào; SourceFile chỉ phục vụ phân tích nguồn và tạo holdout.

Thực nghiệm chạy offline trên máy Windows có RAM 16 GB và artifact trong repository. Phạm vi không gồm thu live traffic, phát sinh tấn công thật, triển khai collector, dashboard hay SIEM. Sơ đồ thời gian thực trong báo cáo là kiến trúc đề xuất cho bước tiếp theo.

## 4. Phương pháp thực hiện

Pipeline dữ liệu chuẩn hóa tên cột/nhãn, thay infinity bằng missing, loại dòng invalid và giá trị âm bất thường, loại toàn bộ vector xung đột nhãn, rồi khử exact duplicate trên cả tám file. Dataset sạch được ghi Parquet theo part và chia 70/15/15 bằng BinaryLabel stratification. Cách xử lý theo chunk/part tránh giữ toàn bộ ma trận feature trong RAM.

SGDClassifier dùng `loss="log_loss"`, StandardScaler fit chỉ trên train và ba epoch `partial_fit`. HGB dùng sample stratified 500,000 dòng train. Validation dùng so sánh mô hình và tuning riêng threshold SGD; source-holdout huấn luyện từng fold từ train; final test chỉ mở cho HGB threshold 0.5 đã khóa. Metric gồm confusion matrix, Accuracy, Precision, Recall, F1, Specificity, FPR/FNR, ROC-AUC, Average Precision và MCC.

## 5. Kết quả đạt được

Từ 2,830,743 dòng raw, cleaning tạo 2,516,489 dòng sạch với 69 feature. Train, validation và test lần lượt có 1,761,542; 377,473; và 377,474 dòng. HGB validation đạt TN=313,597, FP=149, FN=87, TP=63,640, F1=0.998149 và MCC=0.997773. Final locked test đạt TN=313,622, FP=124, FN=104, TP=63,624, F1=0.998211 và MCC=0.997848.

Source-holdout cho kết quả thấp hơn rõ rệt: micro Recall=0.205295, micro F1=0.325827 và micro MCC=0.354923. Hai nhóm kết quả không mâu thuẫn: random split đo khả năng phân loại trong phân bố tương tự, còn source-holdout khảo sát rủi ro khác nguồn.

## 6. Cấu trúc báo cáo

Báo cáo gồm năm chương: cơ sở lý thuyết; yêu cầu và thiết kế; xây dựng pipeline; kịch bản và kết quả thực nghiệm; cuối cùng là đánh giá, hạn chế và hướng phát triển. Phụ lục ghi feature contract, metadata, hash model và artifact chính.
# CHƯƠNG 1. CƠ SỞ LÝ THUYẾT

## 1.1. Tổng quan về IDS, IPS và NIDS

IDS phát hiện sự kiện có khả năng liên quan đến xâm nhập hoặc vi phạm chính sách; IPS bổ sung khả năng can thiệp. Theo NIST, IDPS thực hiện giám sát, phân tích, cảnh báo và hỗ trợ phản ứng [1]. NIDS quan sát lưu lượng tại các điểm mạng quan trọng. Đề tài đi theo hướng flow-based: phân loại từ thống kê phiên kết nối thay vì phân tích payload packet.

## 1.2. Signature-based và anomaly-based detection

Signature-based detection so khớp luật hoặc mẫu đã biết, thường hiệu quả với hành vi đã định nghĩa nhưng khó bao phủ biến thể mới. Anomaly-based detection tìm độ lệch so với hành vi hoặc phân bố tham chiếu. AI_NIDS là supervised binary classification trên nhãn có sẵn, không phải bộ dò bất thường không giám sát. Vì vậy, metric random test không chứng minh phát hiện đầy đủ tấn công chưa biết; source-holdout chỉ khảo sát một dạng khác nguồn trong cùng CICIDS2017.

## 1.3. Phân tích lưu lượng dựa trên network flow

Network flow tóm tắt trao đổi giữa endpoint bằng thời lượng, packet, byte, tốc độ, inter-arrival time, flag và header. So với deep packet inspection, flow analysis không cần đọc toàn bộ payload và phù hợp với xử lý thống kê. CICIDS2017 dùng CICFlowMeter để tạo feature [2]. Khi chuyển sang dữ liệu sống, extractor phải tái tạo đúng định nghĩa, đơn vị và thứ tự 69 feature; chỉ load được model chưa đủ bảo đảm tính tương thích.

## 1.4. Machine Learning trong phát hiện xâm nhập

Supervised learning học ánh xạ từ vector feature sang nhãn từ dữ liệu đã gán nhãn. Hiệu quả phụ thuộc chất lượng nhãn, độ đại diện của dataset, feature và protocol đánh giá. Project dùng ba mức: Dummy Majority làm mốc mất cân bằng, SGD Logistic làm baseline tuyến tính tiết kiệm RAM, và HGB học quan hệ phi tuyến. So sánh nhiều baseline giúp xác định lợi ích thực của mô hình phức tạp hơn.

## 1.5. Bộ dữ liệu CICIDS2017

CICIDS2017 do Canadian Institute for Cybersecurity công bố, gồm traffic BENIGN và nhiều nhóm tấn công [2]. Raw data trong project có 8 CSV, 2,830,743 dòng và 79 cột. Audit ghi nhận 1,358 missing values, 4,376 giá trị +inf, 256,479 duplicate rows theo từng CSV và lỗi ký tự ở nhãn Web Attack. Missing/+inf là số giá trị, còn report cleaning ghi số dòng bị loại; hai đơn vị không được đánh đồng.

## 1.6. Phân loại nhị phân BENIGN và ATTACK

BinaryLabel được định nghĩa BENIGN=0 và mọi Label khác=1. Label chuẩn hóa vẫn được giữ để phân tích per-label. ATTACK là positive class: TP là attack được phát hiện, FN là attack bị bỏ sót, FP là benign bị cảnh báo nhầm và TN là benign được giữ đúng. Label, BinaryLabel và SourceFile không thuộc feature contract.

## 1.7. Dummy Majority Classifier

Dummy Majority luôn dự đoán lớp đa số BENIGN. Trên validation, mô hình có Accuracy=0.831175 nhưng Recall ATTACK=0, TN=313,746 và FN=63,727. Baseline này cho thấy Accuracy có thể cao dù không phát hiện cuộc tấn công nào. Nó chỉ là mốc “trước”, không phải biện pháp phòng thủ.

## 1.8. Logistic Regression và SGDClassifier

Với `loss="log_loss"`, SGDClassifier triển khai bộ phân loại tuyến tính logistic bằng stochastic gradient descent và hỗ trợ `partial_fit` [4]. Project fit StandardScaler theo part chỉ trên train, sau đó huấn luyện ba epoch. SGD phù hợp dữ liệu lớn và RAM giới hạn nhưng đường biên tuyến tính có thể không biểu diễn tốt quan hệ giữa các thống kê flow. Threshold 0.5 đạt F1=0.725612; threshold 0.028 được chọn theo best-F1 validation đạt F1=0.799559.

## 1.9. Gradient Boosting và HistGradientBoostingClassifier

Gradient Boosting xây mô hình cộng dồn theo giai đoạn, mỗi learner cải thiện phần lỗi còn lại [3]. HistGradientBoostingClassifier dùng biểu diễn histogram và cung cấp các tham số như learning rate, số leaf, early stopping và `predict_proba` [5]. HGB trong project học từ sample stratified 500,000 dòng train, không dùng scaler. Khả năng biểu diễn phi tuyến giúp HGB vượt SGD trên random validation, nhưng source-holdout vẫn cần thiết để xem xét phụ thuộc nguồn.

## 1.10. Confusion matrix

Confusion matrix 2x2 chứa TN, FP, FN và TP [6]. Trong NIDS, FP làm tăng cảnh báo sai; FN làm bỏ lọt attack. Final HGB có TN=313,622, FP=124, FN=104 và TP=63,624 trên test. Việc giữ số đếm bên cạnh tỷ lệ giúp đánh giá ảnh hưởng thực tế của lỗi.

## 1.11. Accuracy, Precision, Recall và F1-score

Accuracy là tỷ lệ dự đoán đúng toàn bộ. Precision ATTACK đo độ đúng trong các cảnh báo ATTACK; Recall đo phần ATTACK thật được phát hiện; F1 là trung bình điều hòa giữa Precision và Recall [6]. Với dữ liệu mất cân bằng, các metric này phải đọc cùng nhau. Final HGB đạt Accuracy=0.999396, Precision=0.998055, Recall=0.998368 và F1=0.998211 trong random stratified test.

## 1.12. Specificity, FPR và FNR

Specificity là tỷ lệ BENIGN nhận diện đúng; FPR là phần BENIGN bị gắn nhãn ATTACK; FNR là phần ATTACK bị bỏ sót. FPR liên quan tải cảnh báo, còn FNR liên quan rủi ro an ninh. Final test có FPR=0.000395, tương ứng 124 FP trên 313,746 BENIGN. Monday benign-only holdout có FPR=0.000282 nhưng thuộc thí nghiệm source-holdout, không phải final test.

## 1.13. ROC-AUC và Average Precision

ROC-AUC đánh giá khả năng xếp hạng positive/negative qua nhiều threshold. Average Precision tóm tắt đường Precision-Recall; PR đặc biệt hữu ích khi lớp dương quan trọng và dữ liệu mất cân bằng [7]. Hai metric không thay thế confusion matrix tại threshold vận hành. Final HGB đạt ROC-AUC=0.999991 và Average Precision=0.999952 với threshold quyết định 0.5 đã khóa.

## 1.14. Matthews Correlation Coefficient

MCC kết hợp TP, TN, FP và FN, có miền từ -1 đến 1; giá trị 1 là dự đoán hoàn hảo, 0 gần mức không tương quan và giá trị âm phản ánh quan hệ ngược [6], [8]. MCC bổ sung cho Accuracy/F1 chứ không phải metric duy nhất. HGB final test đạt 0.997848, trong khi source-holdout micro MCC=0.354923.

## 1.15. Mất cân bằng dữ liệu và cách đọc metric

Khoảng 83.1% mỗi split là BENIGN. Vì vậy, báo cáo ưu tiên confusion matrix, Recall/F1 ATTACK, FPR và MCC bên cạnh Accuracy. Project không dùng SMOTE, undersampling hoặc class_weight trong baseline đầu tiên; lựa chọn này giữ phân bố quan sát để tạo mốc thực nghiệm rõ ràng. Các kỹ thuật cân bằng chỉ nên được thử trong thí nghiệm riêng và đánh giá trên tập không bị resample.

## 1.16. Nguy cơ data leakage

Leakage xuất hiện khi model nhận thông tin không có hợp lệ lúc suy luận hoặc khi test ảnh hưởng training/tuning. Rủi ro chính là đưa Label/BinaryLabel/SourceFile vào feature, để duplicate/conflict xuyên split, hoặc dùng test chọn model/threshold. Pipeline kiểm soát bằng 69-feature contract, cleaning toàn cục, tách split và metadata final test. Random split vẫn có thể chia sẻ phân bố SourceFile, nên source-holdout được dùng như đánh giá bổ sung chứ không thay thế final test.
# CHƯƠNG 2. PHÂN TÍCH YÊU CẦU VÀ THIẾT KẾ HỆ THỐNG

## 2.1. Bài toán đặt ra

Bài toán của đề tài là xây dựng một pipeline phân loại flow mạng thành hai lớp BENIGN và ATTACK trên CICIDS2017. Đây là bài toán nhị phân, có giám sát, sử dụng 69 feature flow cuối cùng. Đầu vào của mô hình là vector đặc trưng số của từng flow. Đầu ra là xác suất hoặc nhãn dự đoán cho BinaryLabel. Label gốc và SourceFile được giữ trong dữ liệu sau làm sạch để phục vụ phân tích, nhưng không được đưa vào mô hình.

Yêu cầu quan trọng là kết quả phải có thể tái lập và có kiểm soát. Do dữ liệu ban đầu có hơn 2.8 triệu dòng, pipeline cần tiết kiệm RAM cho máy 16 GB. Các bước lớn như cleaning, split và training baseline được thiết kế theo part hoặc theo sample. Test chỉ được dùng sau khi mô hình và threshold đã khóa.

## 2.2. Yêu cầu chức năng

Hệ thống cần thực hiện các chức năng chính: audit dữ liệu raw, làm sạch dữ liệu, tạo BinaryLabel, giữ Label và SourceFile làm metadata, tạo train/validation/test split, huấn luyện baseline, đánh giá validation, phân tích threshold, chạy source-holdout và đánh giá final locked test. Ngoài ra, hệ thống cần tạo report CSV/JSON/MD/PNG để phục vụ kiểm chứng.

Các chức năng này không nhằm tạo một sản phẩm realtime hoàn chỉnh. Chúng tạo pipeline offline có thể kiểm tra được. Việc giữ artifact như CSV summary, metadata JSON và SHA-256 model giúp báo cáo có nguồn đối chiếu thay vì chỉ dựa vào mô tả miệng.

## 2.3. Yêu cầu phi chức năng

Yêu cầu phi chức năng gồm tiết kiệm RAM, tái lập, kiểm soát leakage và không ghi đè dữ liệu raw. Pipeline không concat toàn bộ dữ liệu lớn nếu có nguy cơ vượt RAM. Các bước xử lý dùng pathlib, kiểm tra schema, kiểm tra NaN/inf, kiểm tra duplicate và conflict. Split dùng RANDOM_STATE=42 và stratify theo BinaryLabel.

Về bảo mật thí nghiệm, test phải tách khỏi training/tuning. Validation được phép dùng để so sánh mô hình và chọn threshold SGD, nhưng final test chỉ dùng sau cùng. Source-holdout dùng train split để mô phỏng giữ lại từng nguồn, không sử dụng validation/test cho fold.

## 2.4. Kiến trúc vật lý của môi trường lab

Môi trường lab gồm Windows host, Python virtual environment, thư mục raw CICIDS2017, source code, dữ liệu processed, model artifact và reports. Hình `docs/report/figures/physical_lab_architecture.png` minh họa cấu trúc vật lý này.

![Kiến trúc vật lý lab](figures/physical_lab_architecture.png)

*Hình 2.1. Kiến trúc vật lý của môi trường lab offline trên một máy Windows.*

Lab chạy offline trên dữ liệu đã có. Không có traffic thật được thu trong lúc thực nghiệm, không có tấn công mạng thật được phát sinh, và không có sensor realtime. Điều này cần ghi rõ để tránh hiểu nhầm kết quả như một hệ thống NIDS triển khai thực tế.

## 2.5. Kiến trúc logic của pipeline AI-NIDS

Pipeline logic gồm các khối: Audit, Cleaning, Split, Train baseline, Validation, Source-holdout, Final locked test và Report. Hình `docs/report/figures/logical_ai_nids_pipeline.png` mô tả luồng xử lý.

![Pipeline logic AI-NIDS](figures/logical_ai_nids_pipeline.png)

*Hình 2.2. Luồng xử lý logic từ audit dữ liệu đến báo cáo kết quả.*

Audit cung cấp thống kê raw. Cleaning chuẩn hóa và loại dữ liệu không hợp lệ. Split tạo train/validation/test. Train baseline tạo Dummy, SGD và HGB. Validation dùng để so sánh mô hình. Source-holdout kiểm tra điều kiện khác nguồn. Final locked test đánh giá mô hình đã chọn với threshold đã khóa. Report tổng hợp artifact phục vụ báo cáo.

## 2.6. Kiến trúc triển khai NIDS đề xuất

Kiến trúc NIDS realtime nếu phát triển tiếp sẽ gồm network traffic, flow collector, feature extractor, HGB classifier, kết quả BENIGN/ATTACK, alert/log và dashboard/SIEM. Hình `docs/report/figures/proposed_realtime_nids_architecture.png` chỉ là kiến trúc đề xuất.

![Kiến trúc NIDS đề xuất](figures/proposed_realtime_nids_architecture.png)

*Hình 2.3. Kiến trúc NIDS thời gian thực được đề xuất cho giai đoạn phát triển sau.*

Repository hiện tại chưa triển khai flow collector realtime, chưa có SIEM/dashboard hoàn chỉnh và chưa đánh giá live traffic. Để triển khai thật, feature extractor phải tạo đúng 69 feature tương thích với feature contract, pipeline cần drift monitoring và threshold governance.

## 2.7. Thiết kế dữ liệu

Dữ liệu raw nằm trong 8 file CSV. Sau cleaning, dữ liệu sạch giữ các feature dùng cho ML, Label, BinaryLabel và SourceFile. BinaryLabel được tạo theo quy tắc BENIGN=0, mọi label khác BENIGN=1. Label gốc đã chuẩn hóa vẫn phục vụ phân tích per-label.

Các cột định danh như SourceFile không được dùng làm feature. Nếu dùng SourceFile, mô hình có thể học dấu hiệu nguồn thay vì hành vi lưu lượng. Điều này đặc biệt nguy hiểm vì CICIDS2017 có phân bố attack theo ngày/file. Feature contract cuối cùng gồm 69 feature trong `reports/final_feature_columns.txt`.

## 2.8. Thiết kế train/validation/test split

Dataset sạch 2,516,489 dòng được chia thành train 1,761,542 dòng, validation 377,473 dòng và test 377,474 dòng. Split dùng tỷ lệ 70/15/15, stratify theo BinaryLabel, không stratify theo Label đa lớp. Phân bố chi tiết được trình bày một lần ở Mục 4.3.

Validation được dùng để so sánh mô hình và tuning threshold cho SGD. Test được giữ khóa để đánh giá HGB sau cùng. Không dùng test để chọn mô hình, chọn threshold hoặc điều chỉnh code sau khi xem metric.

## 2.9. Thiết kế feature contract

Feature contract là danh sách 69 feature cuối cùng theo đúng thứ tự. Các script training/evaluation đọc danh sách này từ `reports/final_feature_columns.txt`. Cách này tránh lỗi đổi thứ tự cột hoặc đưa nhầm metadata vào model. Các cột Label, BinaryLabel và SourceFile không thuộc feature contract.

Feature contract cũng là điều kiện cần nếu triển khai realtime. Flow extractor trong môi trường thật phải tạo đúng các feature này. Nếu thiếu feature, sai thứ tự hoặc sai đơn vị, mô hình có thể dự đoán sai dù artifact vẫn load được.

## 2.10. Thiết kế chống data leakage

Thiết kế chống leakage gồm bốn lớp. Lớp thứ nhất là loại bỏ cột không được phép khỏi feature. Lớp thứ hai là split train/validation/test trước khi test được dùng. Lớp thứ ba là metadata flags trong final test, ghi rõ test không dùng training, early stopping, threshold selection hoặc model selection. Lớp thứ tư là source-holdout dùng SourceFile để chia nhóm đánh giá, nhưng không đưa SourceFile vào feature.

Ngoài ra, duplicate và conflict được xử lý toàn cục trong cleaning. Duplicate audit ban đầu chỉ theo từng CSV, còn exact duplicate trong cleaning được kiểm tra trên toàn bộ dữ liệu đã chuẩn hóa, không dùng SourceFile khi so sánh. Đây là một điểm quan trọng để giảm rủi ro cùng một vector xuất hiện ở nhiều split.

## 2.11. Thiết kế artifact, metadata và SHA-256

Project lưu kết quả thực nghiệm vào reports và metadata JSON. Final test metadata chứa SHA-256 model: `553cb984c9c73d915afcce284a956092260af67e55013e2bdd175573ec13a050`. Hash này giúp truy vết model artifact dùng cho final test. Metadata cũng ghi feature count, threshold, library version và các flag chống leakage.

Việc lưu metadata không thay thế cho quản lý model artifact đầy đủ, nhưng là cơ sở tốt cho báo cáo môn học. Khi model joblib không được track trực tiếp hoặc có thể thay đổi trên máy khác, SHA-256 và metadata giúp giảm nguy cơ dùng nhầm artifact.

## 2.12. Ma trận tài sản, mối đe dọa, lỗ hổng, rủi ro và kiểm soát

| Tài sản | Mối đe dọa | Lỗ hổng | Hậu quả | Khả năng xảy ra | Mức ảnh hưởng | Mức rủi ro | Biện pháp kiểm soát | Minh chứng |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dataset | Dữ liệu lỗi, trùng hoặc xung đột nhãn | Raw có NaN/inf, duplicate và nhãn lỗi | Mô hình học từ dữ liệu sai; metric bị lệch | Cao | Cao | Cao | **Đã có:** cleaning toàn cục, loại invalid/conflict/duplicate | `dataset_cleaning_summary.csv`, `removed_rows_by_reason.csv` |
| Test split | Leakage từ test vào lựa chọn mô hình | Test có thể bị dùng để tuning hoặc early stopping | Đánh giá cuối mất tính độc lập | Trung bình | Cao | Cao | **Đã có:** khóa HGB và threshold 0.5 trước test; metadata flags | `hgb_test_metadata.json` |
| Feature contract | Metadata leakage | Label, BinaryLabel hoặc SourceFile bị đưa vào vector đầu vào | Metric cao giả tạo, không phản ánh hành vi flow | Trung bình | Cao | Cao | **Đã có:** danh sách cố định 69 feature và kiểm tra schema | `final_feature_columns.txt` |
| Model artifact | Dùng nhầm hoặc thay đổi artifact | Model binary không được quản lý phiên bản tập trung | Khó tái lập và khó truy vết kết quả | Trung bình | Trung bình | Trung bình | **Đã có:** metadata và SHA-256; **đề xuất:** model registry | `hgb_test_metadata.json` |
| Nguồn dữ liệu triển khai | Distribution shift | Chỉ dùng CICIDS2017, random split chia sẻ phân bố nguồn | FN tăng khi gặp nguồn hoặc kiểu tấn công khác | Cao | Cao | Cao | **Đã có:** source-holdout; **đề xuất:** dataset ngoài và split theo thời gian | `source_holdout_aggregate_metrics.csv` |
| Cảnh báo vận hành | False positive tích lũy | Chưa có giám sát lưu lượng sống và phản hồi analyst | Quá tải cảnh báo, giảm khả năng phản ứng | Trung bình | Trung bình | Trung bình | **Đề xuất:** giám sát FPR, quản trị threshold và SIEM | Kiến trúc đề xuất; chưa có artifact vận hành |
| Feature extractor | Sai khác cách tính feature | Chưa có collector/extractor online tương thích contract | Vector đầu vào sai đơn vị hoặc thiếu cột | Cao | Cao | Cao | **Đề xuất:** kiểm thử contract đầu-cuối với CICFlowMeter tương thích | `final_feature_columns.txt`; chưa triển khai online |

# CHƯƠNG 3. XÂY DỰNG HỆ THỐNG

## 3.1. Môi trường thực hiện

Project chạy trong môi trường Python virtual environment trên Windows host. `requirements.txt` ghi các thư viện cần thiết. Metadata final test ghi scikit-learn 1.9.0 và feature_count=69. Các script được tổ chức theo nhóm data, models và evaluation. Dữ liệu raw nằm trong `data/raw/CICIDS2017`, dữ liệu processed và split nằm trong `data/processed`, còn báo cáo thực nghiệm nằm trong `reports`.

Môi trường này phục vụ thực nghiệm offline. Không có GPU tự động, không có service realtime và không có hệ thống cảnh báo live. Đây là điểm cần nêu rõ trong báo cáo để phân biệt kết quả mô hình với khả năng triển khai vận hành.

## 3.2. Cấu trúc project

Project gồm các thư mục chính: `src/data` cho audit, cleaning và split; `src/models` cho training baseline; `src/evaluation` cho threshold tuning, validation comparison, source-holdout và final test; `reports` cho artifact; `models` cho metadata/model artifact; `docs/report` cho khung báo cáo. Cấu trúc này giúp tách dữ liệu, mô hình, đánh giá và tài liệu.

Cách tổ chức theo module cũng giúp kiểm soát phạm vi. Các script dữ liệu không huấn luyện mô hình. Các script training không đọc test. Script final test không retrain model và không chọn threshold. Những nguyên tắc này làm giảm nguy cơ leakage.

## 3.3. Audit dữ liệu ban đầu

Audit đọc 8 file CSV raw và ghi nhận 2,830,743 dòng, 79 cột, 1,358 missing values, 4,376 giá trị +inf và 256,479 duplicate rows theo từng file. Audit cũng phát hiện một số nhãn Web Attack có lỗi ký tự. Các con số audit giúp nhận diện vấn đề dữ liệu trước khi cleaning.

Cần phân biệt rõ đơn vị. `missing_values` và `positive_infinity` trong audit có thể là số ô hoặc giá trị, không phải số dòng. `duplicate_rows` trong audit là duplicate theo từng CSV. Các số này không được dùng thay thế cho số dòng bị loại trong cleaning toàn cục.

## 3.4. Chuẩn hóa tên cột và nhãn

Pipeline cleaning strip khoảng trắng trong tên cột và trong Label. Các nhãn lỗi ký tự Web Attack được chuẩn hóa thành dạng dùng dấu gạch ngang, ví dụ `Web Attack - Brute Force`, `Web Attack - XSS` và `Web Attack - Sql Injection`. Chuẩn hóa nhãn giúp giảm rủi ro cùng một loại attack bị chia thành nhiều tên do lỗi encoding.

Sau chuẩn hóa, Label gốc vẫn được giữ để phân tích đa lớp. BinaryLabel được tạo để phục vụ phân loại nhị phân. Việc giữ cả hai giúp mô hình nhị phân nhưng báo cáo vẫn có thể phân tích per-label, đặc biệt trong final test và source-holdout.

## 3.5. Xử lý NaN và giá trị vô hạn

Cleaning thay +inf và -inf bằng missing, sau đó loại các dòng có NaN/inf. Số dòng bị loại ở bước này là 2,867; số dòng còn lại sau bước invalid là 2,827,876. Đây là row count, khác với số missing/+inf trong audit.

Loại dòng invalid là lựa chọn đơn giản và minh bạch cho baseline đầu tiên. Project không impute ở bước cleaning vì imputation có thể đưa thêm giả định vào dữ liệu. Scaler hoặc feature selection cũng không thực hiện ở cleaning; chúng thuộc về pipeline model nếu cần.

## 3.6. Xử lý giá trị âm bất thường

Pipeline kiểm tra giá trị âm bất thường ở một số cột như Flow Duration, Flow IAT Min, Flow Bytes/s, Fwd Header Length, Bwd Header Length và min_seg_size_forward. Dòng có giá trị âm trong các cột này bị loại. Bước này loại 2,925 dòng; số dòng còn lại sau negative là 2,824,951.

Một điểm thận trọng là không xem giá trị -1 trong Init_Win_bytes_forward và Init_Win_bytes_backward là lỗi. Điều này giúp tránh loại bỏ các dòng mà giá trị -1 có thể mang ý nghĩa đặc biệt trong cách trích xuất feature.

## 3.7. Xử lý vector xung đột nhãn

Conflict nhãn nhị phân được định nghĩa là các dòng có vector feature giống hệt nhau nhưng xuất hiện cả BinaryLabel=0 và BinaryLabel=1. Với mỗi vector conflict, pipeline loại toàn bộ các dòng thuộc vector đó, không dùng majority vote. Kết quả có 697 conflict vectors và 6,666 dòng conflict bị loại.

Cách xử lý này bảo thủ nhưng phù hợp cho baseline. Nếu cùng một feature vector có cả BENIGN và ATTACK, giữ lại một nhãn theo majority vote có thể đưa nhiễu vào mô hình. Loại toàn bộ vector conflict giúp giảm nguy cơ học sai do nhãn mâu thuẫn.

## 3.8. Xử lý exact duplicate

Exact duplicate cho bài toán nhị phân được xác định bằng toàn bộ feature và BinaryLabel, không dùng SourceFile. Pipeline chỉ giữ một bản ghi của mỗi exact duplicate. Bước này loại 301,796 dòng. Sau exact duplicate, dataset sạch cuối cùng còn 2,516,489 dòng.

Việc không dùng SourceFile khi so sánh duplicate là quan trọng. Nếu SourceFile được dùng trong so sánh, cùng một flow giống hệt ở hai file khác nhau sẽ không bị xem là duplicate. Điều này có thể làm metric optimistic nếu bản sao rơi vào các split khác nhau.

## 3.9. Loại cột không có giá trị thông tin

Cleaning phát hiện và loại các cột hằng toàn 0. Ngoài ra, `Fwd Header Length.1` chỉ bị loại khi đã xác minh giống hoàn toàn `Fwd Header Length`. Pipeline không tự ý loại `Destination Port`, không scaler, không impute và không feature selection ở bước cleaning.

Sau các bước xử lý cột, feature contract cuối cùng có 69 feature. Đây là danh sách duy nhất được dùng cho training và evaluation.

## 3.10. Tập 69 feature cuối cùng

Danh sách 69 feature được lưu trong `reports/final_feature_columns.txt`. Các script training/evaluation đọc đúng thứ tự từ file này. Việc này giúp kiểm soát schema giữa train, validation, test và source-holdout.

Trong báo cáo, danh sách đầy đủ 69 feature nên đưa vào phụ lục. Trong thân bài chỉ cần nêu nhóm feature chính như duration, packet count, byte count, flow rate, IAT, flag/header và một số thống kê forward/backward.

## 3.11. Tạo train/validation/test split

Script split đọc BinaryLabel theo lượt đầu để tạo mảng split_code, sau đó đọc từng part Parquet và ghi dữ liệu vào train, validation hoặc test. Thiết kế này tránh concat toàn bộ 69 feature của 2.5 triệu dòng vào RAM. Split cuối có train 1,761,542 dòng, validation 377,473 dòng và test 377,474 dòng.

Ba split đều giữ Label, BinaryLabel và SourceFile. SourceFile không dùng làm feature, nhưng cần cho phân tích nguồn. Test không được đọc bởi training hoặc validation comparison.

## 3.12. Cấu hình ba mô hình

Ba mô hình dùng cùng feature contract và cùng positive class ATTACK=1, nhưng giữ vai trò khác nhau. Bảng cấu hình dưới đây lấy từ metadata và report thực nghiệm; Dummy không học tham số và không dùng threshold.

| Model | Vai trò | Preprocessing | Train data | Threshold | Tham số chính |
| --- | --- | --- | --- | ---: | --- |
| Dummy Majority | Mốc tối thiểu để phát hiện ảnh hưởng của mất cân bằng | Không | Không huấn luyện; dự đoán toàn BENIGN | N/A | Không có tham số học |
| SGD Logistic | Baseline tuyến tính, out-of-core | StandardScaler `partial_fit` chỉ trên train | 1,761,542 dòng train, 3 epoch | 0.5 mặc định; 0.028 là best-F1 trên validation | `loss="log_loss"`, L2, `alpha=0.0001`, `average=True`, `learning_rate="optimal"`, seed 42 |
| HistGradientBoostingClassifier | Baseline phi tuyến và mô hình được khóa cho final test | Không scaler | Sample stratified 500,000 dòng từ train | 0.5 | `learning_rate=0.1`, `max_iter=200`, `max_leaf_nodes=31`, `min_samples_leaf=50`, L2=1.0, early stopping; thực tế 184 vòng |

## 3.13. Dummy Majority baseline

Dummy Majority dự đoán tất cả là BENIGN. Trên validation, Dummy đạt accuracy 0.831175, TN=313,746, FP=0, FN=63,727 và TP=0. Recall ATTACK bằng 0. Kết quả này chứng minh rằng accuracy cao không đủ để đánh giá IDS trong dữ liệu mất cân bằng.

Dummy là baseline “trước” trong so sánh before/after. Nó không phải giải pháp phòng thủ, nhưng cho thấy mô hình phải vượt qua một mốc tối thiểu.

## 3.14. SGD Logistic baseline

SGD Logistic dùng StandardScaler partial_fit trên train và SGDClassifier `loss="log_loss"`. Training chạy 3 epoch, không dùng class_weight, SMOTE hoặc test. Feature được chuyển sang float32 để giảm RAM. Validation đọc từng part, tích lũy y_true, y_pred và probability_attack.

Ở threshold 0.5, SGD validation có F1=0.725612, recall=0.577761, FP=938 và FN=26,908. Sau threshold sweep trên validation, best_f1 threshold 0.028 đạt F1=0.799559 và recall=0.824501. Tuy vậy, SGD vẫn thấp hơn HGB đáng kể.

## 3.15. Phân tích threshold SGD trên validation

Threshold sweep của SGD chỉ dùng validation. Các chiến lược gồm best_f1, recall_90 và balanced_security. Mục đích là hiểu trade-off precision/recall của baseline tuyến tính, không dùng để điều chỉnh HGB final test.

Việc phân tích threshold nhấn mạnh rằng xác suất mô hình và threshold là hai vấn đề khác nhau. Một mô hình có thể cho xác suất liên tục, nhưng quyết định cảnh báo cần threshold. Trong IDS, threshold quá thấp có thể tăng FP; threshold quá cao có thể tăng FN.

## 3.16. HGB baseline

HGB là mô hình phi tuyến chính. Mô hình được huấn luyện trên sample 500,000 dòng từ train, gồm 415,586 BENIGN và 84,414 ATTACK. HGB validation đạt TN=313,597, FP=149, FN=87, TP=63,640, F1=0.998149, Recall=0.998635 và MCC=0.997773.

HGB dùng threshold 0.5 cho final locked test. Mô hình không được retrain sau khi xem test. Đây là điều kiện quan trọng để giữ ý nghĩa final test.

## 3.17. SourceFile holdout

Source-holdout giữ lại từng SourceFile trong train split làm holdout, huấn luyện HGB trên các source còn lại và đánh giá trên source bị giữ lại. Có 8 fold, trong đó Monday là benign-only. Fold BENIGN-only vẫn có ý nghĩa đo false positive, nhưng không thể tính recall ATTACK.

Source-holdout không phải final test. Nó dùng để kiểm tra điều kiện khó hơn random split: nguồn holdout không xuất hiện trong training của fold, và một số attack label của nguồn holdout có thể unseen trong fold. Mỗi fold huấn luyện một model khác nhau.

## 3.18. Final locked test

Final locked test dùng HGB đã chọn với threshold 0.5. Test có 377,474 dòng. Kết quả final test là TN=313,622, FP=124, FN=104, TP=63,624, Accuracy=0.999396, Precision=0.998055, Recall=0.998368, F1=0.998211, FPR=0.000395 và MCC=0.997848.

Final test không dùng để chọn threshold, không dùng model selection và không dùng early stopping. Metadata final test là bằng chứng cho các điều kiện này.

## 3.19. Cơ chế tái lập và kiểm tra tính toàn vẹn

Project dùng seed cố định, feature list cố định, metadata JSON, report CSV và SHA-256 model. Các script có kiểm tra schema, BinaryLabel, NaN/inf, duplicate/conflict và confusion matrix. Điều này không đảm bảo mọi kết quả sẽ giống tuyệt đối trên mọi máy nếu dependency khác nhau, nhưng giúp giảm rủi ro sai lệch.

Tái lập còn phụ thuộc vào artifact có sẵn. Vì model joblib có thể không được track trong Git, SHA-256 và metadata cần được lưu cùng report. Khi chuyển máy, cần đảm bảo artifact model tương ứng với metadata final test.

# CHƯƠNG 4. KỊCH BẢN THỰC NGHIỆM VÀ KẾT QUẢ

## 4.1. Thiết lập thực nghiệm

Thực nghiệm dùng dữ liệu CICIDS2017 đã làm sạch, chia train/validation/test theo BinaryLabel. Positive class là ATTACK=1. Các metric chính gồm Accuracy, Precision ATTACK, Recall ATTACK, F1 ATTACK, Specificity, FPR, FNR, ROC-AUC, Average Precision, MCC và confusion matrix. Các mô hình được so sánh trên validation gồm Dummy Majority, SGD Logistic threshold 0.5, SGD Logistic best_f1 threshold 0.028 và HGB threshold 0.5.

Final test chỉ chạy sau khi mô hình HGB và threshold 0.5 đã khóa. Source-holdout là thí nghiệm riêng trên train split, không dùng validation/test để huấn luyện fold. Ba kịch bản dưới đây có mục tiêu và phạm vi bằng chứng riêng.

| Kịch bản | Thiết lập | Dữ liệu | Nguy cơ kiểm tra | Biện pháp kiểm soát | Metric | Minh chứng trước | Minh chứng sau | Acceptance criteria | Hạn chế |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hoạt động BENIGN bình thường | Đưa flow BENIGN qua bộ phân loại | Monday benign-only holdout và BENIGN trong final test | Cảnh báo nhầm gây quá tải | Cleaning; 69-feature contract; loại metadata khỏi feature | TN, FP, Specificity, FPR | Dummy FP=0 nhưng Recall ATTACK=0 | Monday: FP=99, FPR=0.000282; final test: FP=124, FPR=0.000395 | Báo cáo số FP thật, FPR thấp và không dự đoán toàn BENIGN | Monday thuộc train source-holdout; chưa phải traffic sống |
| Lưu lượng ATTACK | Đánh giá HGB threshold 0.5 đã khóa | Validation và final locked test | Bỏ lọt tấn công; leakage từ test | Tách split; khóa model/threshold; metadata flags | TP, FN, Precision, Recall, F1, MCC | Dummy Recall=0; SGD 0.5 F1=0.725612 | Final test TP=63,624, FN=104, F1=0.998211 | Confusion matrix khớp tổng dòng; metric hợp lệ; test không dùng tuning | Random split không đại diện đầy đủ nguồn mới |
| Distribution shift/khác nguồn | Mỗi fold giữ lại một SourceFile | Train split, 8 source-holdout folds | Suy giảm khi nguồn/label không có trong train fold | SourceFile chỉ dùng chia nhóm; unseen label báo cáo riêng | Recall, F1, FPR, MCC, FN | HGB random validation Recall=0.998635 | Aggregate Recall=0.205295, F1=0.325827 | Fold mixed báo cáo Recall/F1; fold BENIGN-only báo cáo FPR; không gộp với test | Mỗi fold là model riêng; không phải kiểm thử zero-day hoàn chỉnh |

## 4.2. Phân bố dữ liệu sau làm sạch

Bảng sau tóm tắt các mốc chính của cleaning.

| Bước | Số dòng / số lượng | Ghi chú |
| --- | ---: | --- |
| Raw rows | 2,830,743 | 8 CSV, 79 cột |
| Removed NaN/inf rows | 2,867 | Row count cleaning |
| Rows after NaN/inf | 2,827,876 | Không cùng đơn vị với audit missing/+inf |
| Removed suspicious negative rows | 2,925 | Theo các cột kiểm tra |
| Rows after suspicious negative | 2,824,951 | Sau bước negative |
| Conflict vectors | 697 | Feature vector có cả BinaryLabel 0 và 1 |
| Removed conflict rows | 6,666 | Loại toàn bộ vector conflict |
| Removed exact duplicate rows | 301,796 | Exact duplicate theo feature + BinaryLabel |
| Final clean rows | 2,516,489 | Dataset sạch cuối cùng |
| Feature count | 69 | Không gồm Label/BinaryLabel/SourceFile |

Các số liệu này lấy từ `dataset_cleaning_summary.csv` và `removed_rows_by_reason.csv`. Không dùng số audit missing/+inf như số dòng bị loại.

## 4.3. Phân bố train/validation/test

Split cuối cùng có train 1,761,542 dòng, validation 377,473 dòng và test 377,474 dòng. Tỷ lệ ATTACK ở các split gần giống nhau nhờ stratify BinaryLabel. Hình sau trực quan hóa phân bố lớp.

![Phân bố BENIGN/ATTACK theo split](figures/split_class_distribution.png)

*Hình 4.1. Phân bố BENIGN và ATTACK trong ba tập Train, Validation và Test.*

| Split | Rows | BENIGN | ATTACK | Vai trò |
| --- | ---: | ---: | ---: | --- |
| Train | 1,761,542 | 1,464,146 | 297,396 | Fit scaler/model, source-holdout |
| Validation | 377,473 | 313,746 | 63,727 | So sánh model, tuning SGD |
| Test | 377,474 | 313,746 | 63,728 | Final locked test |

## 4.4. So sánh Dummy, SGD và HGB trên validation

Validation comparison cho thấy sự khác biệt rõ giữa baseline đơn giản, baseline tuyến tính và baseline phi tuyến. Dummy Majority đạt accuracy 0.831175 nhưng recall ATTACK=0. SGD threshold 0.5 cải thiện khả năng phát hiện ATTACK nhưng còn bỏ sót nhiều. SGD best_f1 threshold 0.028 tăng recall và F1, nhưng đổi lại FP tăng. HGB đạt kết quả tốt nhất trên validation.

| Model | Threshold | Accuracy | Precision ATTACK | Recall ATTACK | F1 ATTACK | MCC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy majority | N/A | 0.831175 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 313,746 | 0 | 63,727 | 0 |
| SGD Logistic | 0.50 | 0.926230 | 0.975157 | 0.577761 | 0.725612 | 0.717612 | 312,808 | 938 | 26,908 | 36,819 |
| SGD Logistic best_f1 | 0.028 | 0.930210 | 0.776081 | 0.824501 | 0.799559 | 0.757863 | 298,586 | 15,160 | 11,184 | 52,543 |
| HGB | 0.50 | 0.999375 | 0.997664 | 0.998635 | 0.998149 | 0.997773 | 313,597 | 149 | 87 | 63,640 |

![Validation model comparison](../../reports/figures/validation_model_metrics_comparison.png)

*Hình 4.2. So sánh các metric validation của Dummy, hai cấu hình SGD và HGB.*

HGB vượt trội về F1, Recall và MCC. Tuy nhiên, kết luận này chỉ áp dụng cho validation cùng cơ chế random stratified split. Cần tiếp tục kiểm tra final test và source-holdout.

## 4.5. Minh chứng trước và sau khi áp dụng mô hình chính

Trong báo cáo này, “trước” được định nghĩa là Dummy Majority và SGD Logistic. “Sau” là HGB. So sánh trước/sau chỉ dùng cùng validation split để đảm bảo công bằng. Final test không dùng để lựa chọn mô hình, không dùng để tuning threshold và không dùng để điều chỉnh code.

Kết quả trước/sau cho thấy HGB giảm mạnh FN so với SGD và loại bỏ nhược điểm nghiêm trọng của Dummy. Dummy không phát hiện ATTACK nào. SGD best_f1 còn 11,184 FN và 15,160 FP. HGB chỉ còn 87 FN và 149 FP trên validation. Đây là bằng chứng chính rằng mô hình phi tuyến phù hợp hơn baseline tuyến tính trong điều kiện random validation.

## 4.6. Kịch bản 1: Hoạt động BENIGN bình thường

Thiết lập của kịch bản là đánh giá khả năng tránh cảnh báo nhầm trên lưu lượng BENIGN. Dữ liệu đầu vào gồm Monday benign-only source-holdout và các dòng BENIGN trong final locked test. Hành vi kiểm thử là đưa flow BENIGN vào mô hình và đếm số flow bị dự đoán ATTACK.

Biện pháp kiểm soát gồm cleaning dữ liệu, feature contract 69 cột, loại Label/BinaryLabel/SourceFile khỏi feature và dùng FPR/Specificity để đo false alarm. Metric trọng tâm là TN, FP, Specificity và FPR. Minh chứng trước là Dummy Majority có FP=0 nhưng không phát hiện ATTACK, do đó không thể xem là giải pháp an ninh. Minh chứng sau là HGB giữ FPR thấp trên validation, Monday benign-only và final BENIGN test.

Monday holdout có 351,409 dòng BENIGN, FP=99 và FPR=0.000282. Final BENIGN test có 313,746 dòng BENIGN, FP=124 và FPR=0.000395. Acceptance criteria của kịch bản là số FP phải được báo cáo rõ, FPR thấp và không đánh đổi bằng cách dự đoán tất cả là BENIGN như Dummy. Hạn chế là Monday holdout thuộc source-holdout train split, không phải final test, và cả hai đều không phải live traffic.

## 4.7. Kịch bản 2: Hành vi vi phạm hoặc lưu lượng ATTACK

Kịch bản 2 đánh giá khả năng phát hiện ATTACK trong cùng cơ chế random stratified split. Dữ liệu đầu vào gồm validation và final locked test. Hành vi kiểm thử là dự đoán nhãn cho flow và đo TP, FN, Recall, F1, MCC. Biện pháp kiểm soát gồm HGB threshold 0.5 khóa trước test, metadata chống leakage và không dùng test để tuning.

Trên final locked test, HGB đạt TN=313,622, FP=124, FN=104 và TP=63,624. Accuracy=0.999396, Precision=0.998055, Recall=0.998368, F1=0.998211, FPR=0.000395 và MCC=0.997848. Hình confusion matrix dưới đây cho thấy số lỗi rất nhỏ so với tổng số dòng test.

![Final test confusion matrix](figures/final_test_confusion_matrix.png)

*Hình 4.3. Ma trận nhầm lẫn của HGB trên final locked test.*

Per-label final test cần được đọc thận trọng. Một số label ít mẫu như Heartbleed, SQL Injection và Infiltration không đủ lớn để kết luận chắc chắn. Bot là nguồn lớn nhất của false negative trong final test, vì attack detection rate của Bot thấp hơn nhiều label phổ biến khác. Điều này cho thấy dù metric tổng thể rất cao, vẫn cần phân tích theo label.

## 4.8. Kịch bản 3: Sự cố distribution shift hoặc khác nguồn

Kịch bản 3 dùng source-holdout để mô phỏng điều kiện nguồn lưu lượng khác training. Mỗi fold giữ lại một SourceFile làm holdout, huấn luyện một model HGB khác trên các source còn lại, rồi đánh giá trên holdout. Đây không phải final test và không phải bằng chứng zero-day hoàn chỉnh. Attack label của nguồn holdout có thể không xuất hiện trong train của fold, vì vậy đây là điều kiện khó hơn random split.

Kết quả aggregate source-holdout cho thấy Recall và F1 giảm mạnh khi nguồn holdout không xuất hiện trong training của fold. Bảng sau lấy trực tiếp từ `source_holdout_aggregate_metrics.csv`.

| Metric aggregate | Giá trị |
| --- | ---: |
| Tổng TN | 1,447,833 |
| Tổng FP | 16,313 |
| Tổng FN | 236,342 |
| Tổng TP | 61,054 |
| Micro Accuracy | 0.856572 |
| Micro Precision ATTACK | 0.789148 |
| Micro Recall ATTACK | 0.205295 |
| Micro F1 ATTACK | 0.325827 |
| Micro FPR | 0.011142 |
| Micro MCC | 0.354923 |
| Macro Recall ATTACK (7 mixed folds) | 0.212075 |
| Macro F1 ATTACK (7 mixed folds) | 0.246108 |

![Source-holdout recall/FPR](../../reports/source_holdout/figures/source_holdout_fold_recall_fpr.png)

*Hình 4.4. Recall ATTACK và FPR theo từng source-holdout fold.*

## 4.9. Kết quả 8 source-holdout folds

Source-holdout gồm 8 fold tương ứng 8 SourceFile. Monday là fold BENIGN-only nên các metric ATTACK được ghi N/A; FPR vẫn xác định được. Mỗi fold huấn luyện một HGB riêng và chỉ dùng để phân tích khả năng khái quát theo nguồn.

| Fold | Source | Rows | Attack rows | Precision | Recall | F1 | FPR | MCC | FP | FN |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv | 155,974 | 89,608 | 0.999259 | 0.631662 | 0.774034 | 0.000633 | 0.648752 | 42 | 33,006 |
| 2 | Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv | 148,031 | 63,055 | 0.494751 | 0.005979 | 0.011815 | 0.004531 | 0.010007 | 385 | 62,678 |
| 3 | Friday-WorkingHours-Morning.pcap_ISCX.csv | 126,034 | 1,359 | 0.000000 | 0.000000 | 0.000000 | 0.000160 | -0.001315 | 20 | 1,359 |
| 4 | Monday-WorkingHours.pcap_ISCX.csv | 351,409 | 0 | N/A | N/A | N/A | 0.000282 | N/A | 99 | 0 |
| 5 | Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv | 171,258 | 25 | 0.000000 | 0.000000 | 0.000000 | 0.090853 | -0.003819 | 15,557 | 25 |
| 6 | Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv | 109,413 | 1,488 | 0.972244 | 0.823925 | 0.891961 | 0.000324 | 0.893726 | 35 | 262 |
| 7 | Tuesday-WorkingHours.pcap_ISCX.csv | 286,935 | 6,450 | 0.075581 | 0.002016 | 0.003926 | 0.000567 | 0.008773 | 159 | 6,437 |
| 8 | Wednesday-workingHours.pcap_ISCX.csv | 412,488 | 135,411 | 0.994390 | 0.020944 | 0.041023 | 0.000058 | 0.118360 | 16 | 132,575 |

Hai cực trị đáng chú ý là WebAttacks với Recall=0.823925 và Friday Morning/Infiltration với Recall=0. PortScan và Wednesday cũng có Recall rất thấp dù FPR nhỏ. Vì attack prevalence và nhãn theo nguồn khác nhau, không nên xếp hạng fold chỉ bằng một metric.

## 4.10. Phân tích theo attack label

Bảng unseen attack cho biết số dòng được phát hiện khi một attack label không xuất hiện trong phần train của fold. XSS và Web Attack - Brute Force là hai label nổi bật; Bot, Infiltration và Heartbleed không được phát hiện trong thí nghiệm này. Quy mô mẫu chênh lệch lớn nên detection rate phải luôn đọc cùng số dòng.

| Label | Rows | Detected | Missed | Detection rate |
| --- | ---: | ---: | ---: | ---: |
| Web Attack - XSS | 448 | 397 | 51 | 0.886161 |
| Web Attack - Brute Force | 1,028 | 826 | 202 | 0.803502 |
| DDoS | 89,608 | 56,602 | 33,006 | 0.631662 |
| Web Attack - Sql Injection | 12 | 3 | 9 | 0.250000 |
| DoS GoldenEye | 7,224 | 679 | 6,545 | 0.093992 |
| DoS Hulk | 120,769 | 2,139 | 118,630 | 0.017711 |
| PortScan | 63,055 | 377 | 62,678 | 0.005979 |
| SSH-Patator | 2,259 | 12 | 2,247 | 0.005312 |
| DoS slowloris | 3,728 | 15 | 3,713 | 0.004024 |
| DoS Slowhttptest | 3,685 | 3 | 3,682 | 0.000814 |
| FTP-Patator | 4,191 | 1 | 4,190 | 0.000239 |
| Bot | 1,359 | 0 | 1,359 | 0.000000 |
| Infiltration | 25 | 0 | 25 | 0.000000 |
| Heartbleed | 5 | 0 | 5 | 0.000000 |

![Unseen attack detection](../../reports/source_holdout/figures/unseen_attack_detection_by_label.png)

*Hình 4.5. Detection rate của các attack label không xuất hiện trong phần train tương ứng.*

Phân tích per-label là cần thiết vì metric tổng hợp có thể che khuất hành vi của từng nhóm tấn công. Trong IDS, bỏ sót một nhóm attack quan trọng có thể gây rủi ro dù F1 tổng thể cao.

## 4.11. Kết quả final locked test

Final locked test là đánh giá sau cùng của HGB đã chọn. Test có 377,474 dòng, gồm 313,746 BENIGN và 63,728 ATTACK. Kết quả chính:

| Metric | Giá trị |
| --- | ---: |
| TN | 313,622 |
| FP | 124 |
| FN | 104 |
| TP | 63,624 |
| Accuracy | 0.999396 |
| Precision ATTACK | 0.998055 |
| Recall ATTACK | 0.998368 |
| F1 ATTACK | 0.998211 |
| FPR | 0.000395 |
| MCC | 0.997848 |

Các con số này rất cao trong điều kiện random stratified split. Tính độc lập của lần đánh giá được kiểm tra bằng metadata đi kèm artifact.

| Trường metadata | Giá trị | Ý nghĩa kiểm soát |
| --- | --- | --- |
| `threshold_locked_before_test` | `true` | Threshold được khóa trước khi mở test |
| `test_used_for_training` | `false` | Test không tham gia fit model |
| `test_used_for_early_stopping` | `false` | Test không quyết định số vòng boosting |
| `test_used_for_threshold_selection` | `false` | Test không dùng chọn threshold |
| `test_used_for_model_selection` | `false` | Test không dùng chọn họ mô hình |
| `validation_used_for_training` | `false` | Validation không được gộp vào train của model final |
| `model_retrained_after_test` | `false` | Không fit lại model sau khi xem test |
| `feature_count` | 69 | Khớp feature contract |
| `threshold` | 0.5 | Threshold HGB final |
| `model_n_iter` | 184 | Số vòng boosting thực tế sau early stopping nội bộ |

## 4.12. So sánh validation và final test

Validation và final test của HGB gần tương đương. Bảng đối chiếu dưới đây lấy trực tiếp từ `hgb_validation_vs_test.csv`; sai khác chỉ ở mức nhỏ và không được diễn giải như một bước nhảy hiệu năng.

| Tập đánh giá | Rows | Accuracy | Precision | Recall | F1 | FPR | MCC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation ngẫu nhiên | 377,473 | 0.999375 | 0.997664 | 0.998635 | 0.998149 | 0.000475 | 0.997773 | 313,597 | 149 | 87 | 63,640 |
| Final locked test | 377,474 | 0.999396 | 0.998055 | 0.998368 | 0.998211 | 0.000395 | 0.997848 | 313,622 | 124 | 104 | 63,624 |

![Validation vs final test](figures/validation_vs_final_test.png)

*Hình 4.6. So sánh HGB trên validation ngẫu nhiên và final locked test.*

Tuy nhiên, validation và test đều đến từ cùng cơ chế random stratified split. Chúng trả lời câu hỏi: mô hình hoạt động thế nào khi train/test chia ngẫu nhiên có stratify. Chúng không trả lời đầy đủ câu hỏi: mô hình hoạt động thế nào khi nguồn traffic hoàn toàn khác training.

## 4.13. So sánh random validation với source-holdout

Random validation/test và source-holdout là hai thiết kế đánh giá khác nhau. Random split cho thấy khả năng phân loại khi dữ liệu cùng phân bố được chia ngẫu nhiên. Source-holdout kiểm tra điều kiện khó hơn: giữ lại từng SourceFile khỏi training của fold. Vì vậy, không được cộng hoặc lấy trung bình metric giữa chúng.

Random validation Recall=0.998635, trong khi source-holdout micro Recall=0.205295. Sự khác biệt lớn không phủ nhận final test; nó cho thấy final test và source-holdout trả lời hai câu hỏi khác nhau. Final test chứng minh mô hình ổn định trên random split. Source-holdout chỉ ra rủi ro distribution shift và unseen attack label.

![Random validation vs source-holdout](../../reports/source_holdout/figures/random_vs_source_holdout_metrics.png)

*Hình 4.7. Khác biệt giữa random validation và đánh giá source-holdout.*

## 4.14. Timing, throughput và model size

Báo cáo efficiency cho thấy HGB có model size 729,233 bytes trong validation comparison. Final test ghi test read and inference 7.041296 giây, total evaluation 7.383578 giây và throughput 53,608.59477 flows/s. Các số này hữu ích để tham khảo hiệu năng batch/offline.

Không nên diễn giải throughput này thành cam kết realtime. Throughput phụ thuộc máy, cách đọc file, batch size, feature extraction và môi trường triển khai. Trong hệ thống realtime, chi phí trích xuất feature từ network traffic có thể lớn hơn nhiều so với chi phí model inference.

## 4.15. Thảo luận kết quả

Kết quả cho thấy HGB là mô hình tốt nhất trong các baseline hiện có trên validation và final random test. HGB giảm mạnh FN và FP so với SGD, đồng thời tránh nhược điểm của Dummy. Final test xác nhận mô hình không suy giảm đáng kể so với validation.

Tuy nhiên, source-holdout là cảnh báo quan trọng. Khi nguồn traffic bị giữ lại khỏi training, recall giảm mạnh. Điều này phù hợp với trực giác an ninh mạng: traffic và attack pattern phụ thuộc môi trường, thời điểm, cấu hình hệ thống và cách thu thập. Vì vậy, mô hình cần được đánh giá thêm trên dataset ngoài, split theo ngày/nguồn nghiêm ngặt hơn và traffic thực nếu muốn triển khai.

# CHƯƠNG 5. ĐÁNH GIÁ VÀ KHẢ NĂNG TRIỂN KHAI

## 5.1. Kết quả và điểm mạnh

Đề tài đã hoàn thành một pipeline AI_NIDS ở mức thực nghiệm offline: audit raw CSV, làm sạch toàn cục, tạo split, xây dựng ba baseline, so sánh validation, đánh giá source-holdout và mở final locked test sau khi khóa HGB. Chuỗi artifact CSV/JSON/PNG cho phép đối chiếu số dòng, feature contract, confusion matrix, metric và hash model. Đây là điểm mạnh quan trọng so với cách chỉ ghi lại một con số Accuracy cuối cùng.

HGB phù hợp hơn baseline tuyến tính trong random validation. Với 500,000 dòng train sample, mô hình đạt F1=0.998149 và MCC=0.997773 trên validation; final locked test giữ mức F1=0.998211 và MCC=0.997848. Feature contract 69 cột loại Label, BinaryLabel và SourceFile khỏi đầu vào. Metadata cũng xác nhận test không tham gia training, early stopping, threshold selection hoặc model selection. Vì vậy, kết quả final có nguồn truy vết và phạm vi sử dụng rõ ràng.

## 5.2. Ý nghĩa an ninh của sai số

False positive tạo cảnh báo nhầm và có thể gây quá tải người vận hành. Trên final test, HGB có 124 FP trong 313,746 flow BENIGN, tương ứng FPR=0.000395. Monday benign-only holdout có 99 FP trên 351,409 flow, FPR=0.000282. Ngược lại, false negative là flow ATTACK bị bỏ qua: final test có 104 FN trong 63,728 flow ATTACK. Các số tuyệt đối phải được xem cùng tỷ lệ vì trong hệ thống có lưu lượng lớn, một tỷ lệ nhỏ vẫn có thể tạo nhiều sự kiện.

Phân tích theo nhãn bổ sung góc nhìn mà metric tổng hợp không thể hiện. Bot là nguồn FN đáng chú ý trên final test; trong source-holdout, Bot, Infiltration và Heartbleed có detection rate bằng 0. Kết quả này không phủ nhận hiệu năng random test, nhưng cho thấy quyết định triển khai không thể chỉ dựa trên một metric toàn cục.

## 5.3. Hạn chế và hướng khắc phục

| Hạn chế | Ảnh hưởng | Minh chứng | Hướng khắc phục | Trạng thái |
| --- | --- | --- | --- | --- |
| Chỉ đánh giá trên CICIDS2017 | Không đại diện đầy đủ cho mạng, thiết bị và tấn công hiện đại | Dataset raw và các report đều thuộc CICIDS2017 | Đánh giá trên dataset ngoài và traffic hợp pháp được thu có phê duyệt | Đề xuất, chưa triển khai |
| Random stratified split chia sẻ phân bố nguồn | Metric có thể lạc quan khi train/test cùng kiểu nguồn | Validation Recall=0.998635 nhưng source-holdout micro Recall=0.205295 | Dùng split theo ngày, nguồn và thời gian nghiêm ngặt hơn | Source-holdout đã có; đánh giá ngoài chưa có |
| Source-holdout dùng model riêng cho từng fold | Không phải final test của một model duy nhất | 8 fold; Monday chỉ có BENIGN | Báo cáo riêng fold mixed/benign-only và thử protocol cross-source chuẩn hóa | Phân tích hiện có, mở rộng được đề xuất |
| Một số attack label rất ít mẫu | Metric per-label dao động, khó khái quát | Heartbleed 5 dòng, SQL Injection 12 dòng trong unseen report | Thu thập thêm mẫu và dùng khoảng tin cậy khi đủ dữ liệu | Chưa triển khai |
| Feature đã được trích sẵn | Chưa chứng minh extractor online tái tạo đúng 69 feature | `final_feature_columns.txt`; chưa có collector | Xây flow collector và test contract đầu-cuối | Đề xuất, chưa triển khai |
| Chưa giám sát drift và hiệu chỉnh xác suất | Threshold có thể mất phù hợp theo thời gian | Source-holdout suy giảm mạnh; chưa có report drift | Theo dõi phân bố feature, FPR/FN và calibration trên dữ liệu riêng | Đề xuất, chưa triển khai |
| Artifact chưa có model registry tập trung | Có nguy cơ dùng nhầm version khi chuyển môi trường | Metadata có SHA-256 nhưng joblib quản lý cục bộ | Version hóa model, metadata, dependency và feature schema cùng release | Mới có hash/metadata |
| Chưa có alerting hoặc SIEM | Chưa đánh giá độ trễ đầu-cuối và quy trình phản ứng | Throughput hiện tại chỉ là batch inference | Tích hợp queue, log, alert, dashboard và đo latency đầu-cuối | Đề xuất, chưa triển khai |

Bảng trên phân biệt biện pháp đã có với hướng khắc phục mới được đề xuất. Source-holdout, feature contract và metadata chống leakage là kiểm soát đã triển khai. Dataset ngoài, extractor online, drift monitoring, model registry và SIEM chưa có artifact thực nghiệm nên không được mô tả như chức năng hoàn thành.

## 5.4. Khả năng sử dụng hiện tại

Pipeline phù hợp cho phân tích batch/offline trên dữ liệu flow đã trích xuất. Cách xử lý theo part và sample đáp ứng giới hạn RAM 16 GB; các report hỗ trợ so sánh mô hình, kiểm tra dữ liệu và truy vết final test. Throughput final test 53,608.59477 flow/s phản ánh một lần đánh giá batch gồm đọc và dự đoán trong môi trường lab. Con số này không bao gồm chi phí thu packet, tạo flow, trích feature, truyền cảnh báo hay lưu log nên không phải cam kết thông lượng của NIDS vận hành.

Rủi ro lớn nhất là áp dụng kết quả vượt quá phạm vi dữ liệu. Random validation và final test cho thấy HGB ổn định khi các split được tạo bằng cùng cơ chế stratified random. Source-holdout trả lời câu hỏi khác: khả năng xử lý một SourceFile bị loại khỏi training của fold. Hai loại đánh giá bổ sung cho nhau nhưng không được cộng, trung bình hoặc thay thế lẫn nhau.

## 5.5. Kiến trúc đề xuất và quản trị mô hình

Một NIDS thời gian thực phát triển từ project cần flow collector, feature extractor tương thích 69 cột, HGB classifier, bộ quyết định BENIGN/ATTACK, alert/log và dashboard/SIEM. Hai thành phần quản trị cần chạy song song là drift monitoring và threshold governance. Drift monitoring theo dõi thay đổi phân bố đầu vào và hiệu năng sau khi có nhãn phản hồi. Threshold governance ghi nhận ai thay đổi threshold, dựa trên tập dữ liệu nào và ảnh hưởng dự kiến tới FP/FN.

Threshold HGB 0.5 trong báo cáo đã khóa trước final test. Khi triển khai, threshold có thể thay đổi theo mức chịu đựng cảnh báo và chi phí bỏ lọt, nhưng phải được chọn bằng validation hoặc dữ liệu vận hành tách riêng. Final locked test đã sử dụng không được tái dùng như tập tuning. Model artifact, feature list, dependency, threshold và metadata cần được phát hành cùng phiên bản để tránh sai khác giữa môi trường huấn luyện và suy luận.

## 5.6. Hướng nghiên cứu tiếp theo

Ưu tiên tiếp theo là kiểm tra khả năng khái quát: dataset ngoài, split theo thời gian/nguồn và dữ liệu mới có quy trình gán nhãn. Sau đó mới phù hợp để xây feature extractor online và thử nghiệm end-to-end trong lab mạng cô lập. Các hướng calibration, giải thích mô hình, drift monitoring và tích hợp SIEM nên được đánh giá bằng acceptance criteria riêng thay vì chỉ bổ sung giao diện.

Project hiện là bằng chứng thực nghiệm cho lõi phân loại flow nhị phân, không phải sản phẩm NIDS vận hành. Nó cũng không chứng minh khả năng phát hiện mọi tấn công chưa biết; unseen-label source-holdout chỉ là phép thử giới hạn trong CICIDS2017. Việc ghi rõ ranh giới này giúp kết quả HGB cao vẫn có ý nghĩa mà không dẫn tới kết luận quá mức.
# KẾT LUẬN

Đề tài đã xây dựng pipeline AI_NIDS cho bài toán phân loại nhị phân BENIGN/ATTACK trên CICIDS2017. Pipeline bắt đầu từ audit dữ liệu raw, làm sạch toàn cục, tạo split, huấn luyện baseline, so sánh validation, phân tích source-holdout và đánh giá final locked test. Dataset sạch cuối cùng có 2,516,489 dòng và 69 feature. Train/validation/test lần lượt có 1,761,542, 377,473 và 377,474 dòng.

Kết quả cho thấy HGB là mô hình tốt nhất trong các baseline hiện có trên random validation và final test. Final locked test đạt Accuracy=0.999396, Precision=0.998055, Recall=0.998368, F1=0.998211, FPR=0.000395 và MCC=0.997848. Đây là kết quả tốt trong phạm vi random stratified split.

Tuy nhiên, source-holdout cho thấy giới hạn quan trọng. Micro Recall chỉ đạt 0.205295 và micro F1=0.325827 khi giữ lại từng SourceFile khỏi training của fold. Vì vậy, báo cáo kết luận thận trọng: mô hình HGB hiệu quả trong điều kiện random split của CICIDS2017, nhưng chưa đủ bằng chứng để khẳng định tổng quát hóa tốt sang nguồn mới, live traffic hoặc zero-day. Để triển khai thực tế, cần đánh giá thêm dataset ngoài, kiểm soát drift, quản trị threshold và xây dựng feature extractor realtime.

# TÀI LIỆU THAM KHẢO

[1] K. Scarfone and P. Mell, *Guide to Intrusion Detection and Prevention Systems (IDPS)*, NIST Special Publication 800-94, National Institute of Standards and Technology, 2007. DOI: 10.6028/NIST.SP.800-94.

[2] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” in *Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP)*, 2018.

[3] J. H. Friedman, “Greedy Function Approximation: A Gradient Boosting Machine,” *The Annals of Statistics*, 2001. DOI: 10.1214/aos/1013203451.

[4] Scikit-learn Developers, “SGDClassifier,” scikit-learn 1.9 documentation.

[5] Scikit-learn Developers, “HistGradientBoostingClassifier,” scikit-learn 1.9 documentation.

[6] Scikit-learn Developers, “Metrics and scoring: quantifying the quality of predictions,” scikit-learn 1.9 documentation.

[7] T. Saito and M. Rehmsmeier, “The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets,” *PLOS ONE*, vol. 10, no. 3, 2015. DOI: 10.1371/journal.pone.0118432.

[8] D. Chicco and G. Jurman, “The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation,” *BMC Genomics*, vol. 21, article 6, 2020. DOI: 10.1186/s12864-019-6413-7.

# PHỤ LỤC

## A. Danh sách 69 feature

Danh sách đầy đủ nằm trong `reports/final_feature_columns.txt`. Báo cáo chính chỉ sử dụng feature count và feature contract; không đưa Label, BinaryLabel hoặc SourceFile vào model.

## B. Cấu hình HGB

HGB được huấn luyện trên sample 500,000 dòng train, không dùng scaler. Metadata mô hình và report training sample nằm trong `models/hist_gradient_boosting_baseline_metadata.json` và `reports/hgb_training_sample_summary.csv`.

## C. Metadata chống leakage

Final test metadata ghi threshold locked trước test, test không dùng cho training, early stopping, threshold selection hoặc model selection. Đây là bằng chứng chính chống leakage ở giai đoạn final test.

## D. SHA-256 model và feature contract

SHA-256 model final test: `553cb984c9c73d915afcce284a956092260af67e55013e2bdd175573ec13a050`. Feature contract gồm 69 feature trong `reports/final_feature_columns.txt`.

## E. Các commit quan trọng

Evidence inventory ghi các commit chính từ khởi tạo project đến final locked test. HEAD liên quan final locked test là `301d6cf` trong artifact trước đó.

## F. Lệnh chạy chính

Các script chính gồm `src/data/audit_dataset.py`, `src/data/prepare_dataset.py`, `src/data/create_splits.py`, `src/models/train_sgd_logistic.py`, `src/models/train_hist_gradient_boosting.py`, `src/evaluation/compare_validation_models.py`, `src/evaluation/run_hgb_source_holdout_fold.py`, `src/evaluation/summarize_hgb_source_holdout.py` và `src/evaluation/evaluate_hgb_test.py`.

## G. Danh sách artifact báo cáo

Artifact chính gồm `reports/dataset_cleaning_summary.csv`, `reports/split_summary.csv`, `reports/validation_model_comparison.csv`, `reports/source_holdout/source_holdout_aggregate_metrics.csv`, `reports/source_holdout/source_holdout_fold_summary.csv`, `reports/final_test/hgb_test_metrics.csv`, `reports/final_test/hgb_test_confusion_matrix.csv`, `reports/final_test/hgb_test_metadata.json` và các hình trong `reports/figures`, `reports/source_holdout/figures`, `docs/report/figures`.










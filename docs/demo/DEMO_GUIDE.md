# Hướng dẫn chạy AI-NIDS Demo

## 1. Yêu cầu môi trường

Ứng dụng là demo offline phục vụ thuyết trình. Máy cần Python 3.11, môi trường ảo của project và các dependency trong `requirements.txt`. Dữ liệu validation đã chia part, model HGB đã khóa, metadata, report CSV và hình minh họa phải nằm đúng cấu trúc repository.

## 2. Kích hoạt môi trường ảo

Mở PowerShell tại thư mục gốc `AI_NIDS`, sau đó chạy:

```powershell
.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn activation script, có thể gọi trực tiếp executable trong `.venv\Scripts` cho từng lệnh.

## 3. Cài Streamlit khi môi trường còn thiếu

`requirements.txt` hiện đã có Streamlit. Cài đầy đủ dependency bằng:

```powershell
python -m pip install -r requirements.txt
```

Nếu các dependency khác đã đủ và chỉ thiếu Streamlit:

```powershell
python -m pip install streamlit
```

## 4. Khởi chạy ứng dụng

```powershell
streamlit run app.py
```

Streamlit sẽ in địa chỉ local, thường là `http://localhost:8501`. Demo không cần kết nối dịch vụ mạng bên ngoài.

## 5. Cấu trúc 5 trang

1. **Tổng quan**: số dòng, feature contract, pipeline, phạm vi demo và phân bố split.
2. **Demo dự đoán flow**: chọn tối đa 100 flow từ validation, xem xác suất ATTACK và confusion matrix của batch.
3. **Final locked test**: trình bày metric, confusion matrix và kết quả per-label từ report đã khóa.
4. **Source-holdout**: trình bày 8 fold, unseen attack label và so sánh với random final test.
5. **Giới hạn và hướng phát triển**: nêu ranh giới thực nghiệm cùng kiến trúc đề xuất.

## 6. Artifact bắt buộc

Các file chính cần có:

- `models/hist_gradient_boosting_baseline.joblib`
- `models/hist_gradient_boosting_baseline_metadata.json`
- `reports/final_feature_columns.txt`
- `reports/split_summary.csv`
- `reports/split_label_distribution.csv`
- `reports/dataset_cleaning_summary.csv`
- `reports/final_test/hgb_test_metrics.csv`
- `reports/final_test/hgb_test_confusion_matrix.csv`
- `reports/final_test/hgb_test_per_label_metrics.csv`
- `reports/source_holdout/source_holdout_fold_summary.csv`
- `reports/source_holdout/source_holdout_aggregate_metrics.csv`
- `reports/source_holdout/unseen_attack_detection_summary.csv`
- `reports/source_holdout/random_vs_source_holdout_comparison.csv`
- Các hình PNG trong `docs/report/figures` và `reports/source_holdout/figures`
- Các Parquet part trong thư mục validation đã được tạo bởi pipeline chia dữ liệu

## 7. Xử lý lỗi

Ứng dụng hiển thị thông báo ngắn khi thiếu model, metadata, report, hình, thư mục validation, Parquet part hoặc feature. Mở expander **Chi tiết lỗi kỹ thuật** để xem nguyên nhân. Không thay artifact trong lúc đang demo; dừng ứng dụng, phục hồi đúng file rồi khởi động lại.

Nếu preset báo không đủ dòng, giảm số flow hoặc kiểm tra `split_label_distribution.csv` và các part validation. Nếu model không nạp được, kiểm tra đúng `.venv` và phiên bản dependency theo `requirements.txt`.

## 8. Ranh giới an toàn

- Ứng dụng không train hoặc retrain model.
- Ứng dụng không thay đổi threshold đã khóa là 0.5.
- Dự đoán tương tác chỉ lấy flow từ validation split.
- Final locked test chỉ đọc report đã tạo, không chạy model lại trên dữ liệu test.
- Source-holdout chỉ đọc report đã tạo, không chạy lại 8 fold.
- Ứng dụng không thu traffic trực tiếp và không phát sinh tấn công mạng.

## 9. Gợi ý trước buổi thuyết trình

Khởi động ứng dụng một lần, mở đủ 5 trang và thử ba preset BENIGN, DDoS, Bot. Giữ seed 42 để kết quả mẫu có thể tái lập. Không diễn giải batch demo nhỏ như metric tổng thể; metric chính thức nằm ở trang Final locked test và Source-holdout.


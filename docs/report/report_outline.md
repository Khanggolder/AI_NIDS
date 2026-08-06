# De cuong bao cao AI_NIDS

## Quy mo bao cao

- Yeu cau toi thieu cua bai bao cao: noi dung chinh khong duoi 20 trang, khong tinh bia, loi cam on, muc luc, danh muc bang/hinh, phu luc va tai lieu tham khao.
- Muc tieu viet noi dung chinh: 24-28 trang.
- Phu luc du kien: 6-10 trang.
- Cach doc ket qua: tach bach random validation, final locked random test va source-holdout. Khong cong hoac trung binh metric giua cac thiet ke danh gia khac nhau.
- Khong thay doi so lieu thuc nghiem trong report; chi dien giai dung ngu canh.

## Phan mo dau

| Muc | Muc dich | Noi dung phai viet | So trang goi y | Bang/Hinh | Nguon |
| --- | --- | --- | ---: | --- | --- |
| Ly do chon de tai | Neu bai toan phat hien xam nhap mang bang ML. | Muc tieu nhi phan BENIGN/ATTACK, vai tro NIDS, ly do chon CICIDS2017. | 1.0 | Bang thuat ngu ngan. | `README.md`, tai lieu hoc thuat ngoai. |
| Muc tieu va pham vi | Dong khung bai tap lon. | Xay dung pipeline du lieu, baseline ML, danh gia validation/test va source-holdout. | 1.0 | So do logic tong quan. | `src/`, `reports/`. |
| Cau truc bao cao | Huong dan doc. | 5 chuong, ket luan, phu luc va references. | 0.5 | Khong bat buoc. | Tai lieu nay. |

## Chuong 1: Co so ly thuyet va du lieu

| Muc | Noi dung phai viet | Bang/Hinh | Nguon va ghi chu |
| --- | --- | --- | --- |
| IDS/NIDS va flow-based detection | Khai niem IDS/NIDS, flow, binary classification, confusion matrix. | Bang thuat ngu, so do NIDS de xuat. | Can trich dan hoc thuat; code noi bo khong thay the academic references. |
| Dataset CICIDS2017 | 8 CSV, label da lop, loi ky tu Web Attack, van de NaN/inf/duplicate. | Bang raw audit, dataset flow. | Raw 2,830,743 dong, 79 cot; audit missing 1,358, +inf 4,376, duplicate per CSV 256,479. |
| Thuat toan baseline | Dummy majority, SGD Logistic, HistGradientBoostingClassifier. | Bang model configuration. | Can academic references cho Logistic/SGD/HGB. |
| Metric danh gia | Accuracy, Precision, Recall, F1, Specificity, FPR, FNR, ROC-AUC, Average Precision, MCC. | Bang cong thuc metric. | Positive class la ATTACK/BinaryLabel=1. |

## Chuong 2: Phan tich yeu cau va thiet ke he thong

| Muc | Muc dich | Noi dung phai viet | Bang/Hinh | Ghi chu leakage/implementation |
| --- | --- | --- | --- | --- |
| 2.1. Yeu cau chuc nang | Chuyen muc tieu project thanh yeu cau he thong. | Audit, cleaning, split, train baseline, validation, source-holdout, final locked test, report. | Bang yeu cau chuc nang. | Test khong dung cho tuning/model selection. |
| 2.2. Yeu cau phi chuc nang | Neu rang buoc RAM/reproducibility/leakage. | Xu ly chunk/part, feature order co dinh, seed 42, SourceFile chi la metadata. | Bang yeu cau phi chuc nang. | May RAM 16 GB, output Parquet snappy. |
| 2.3. Thiet ke du lieu | Raw -> clean -> split. | Chuan hoa Label/BinaryLabel, SourceFile metadata, loai invalid/negative/duplicate/conflict. | Dataset processing flow. | Clean final 2,516,489 dong, 69 feature. |
| 2.4. Kiến trúc vật lý của môi trường lab | Mo ta moi truong lab vat ly. | Windows host, Python virtual environment, CICIDS2017, source code, model artifact, reports. Lab offline, khong co real network attack, khong thu live traffic. | So do vat ly/lab, bang thanh phan lab. | Day la moi truong mon hoc/offline. |
| 2.5. Kiến trúc logic của pipeline AI-NIDS | Mo ta pipeline logic trong repo. | Audit -> Cleaning -> Split -> Train baseline -> Validation -> Source-holdout -> Final locked test -> Report. | So do logic pipeline. | Source-holdout khong phai final test. |
| 2.6. Kiến trúc triển khai NIDS đề xuất | Gan mo hinh voi kien truc NIDS de xuat. | Flow collector, Feature extractor, HGB model, Alert/log, Dashboard/SIEM. | So do trien khai NIDS de xuat. | Kien truc de xuat, chua realtime implemented. |
| 2.7. Kiem soat leakage | Chung minh cach tranh ro ri du lieu. | Cam Label/BinaryLabel/SourceFile lam feature; threshold final HGB khoa 0.5. | Bang metadata allowed/forbidden. | Metadata final test: test flags false cho training/early stopping/threshold/model selection. |

## Chuong 3: Xay dung pipeline du lieu va mo hinh

| Muc | Noi dung phai viet | So lieu chinh | Ghi chu than trong |
| --- | --- | --- | --- |
| Audit dataset | Doc 8 CSV, strip ten cot, dem missing, duplicate, +inf/-inf, label distribution. | 8 file, 2,830,743 dong, 79 cot. | `missing_values` va `positive_infinity` co the la value/cell counts; duplicate audit la per CSV. |
| Cleaning pipeline | Ba pass: profile, find conflicts bang bitmask, write Parquet va validate. | After invalid 2,827,876; after negative 2,824,951; final 2,516,489. | `removed_nan_or_infinite` la row count bi loai, khong cung don vi voi audit missing/+inf. Duplicate cleaning la exact duplicate global. |
| Split pipeline | Doc BinaryLabel, tao split_code bang global row index, ghi train/validation/test. | Train 1,761,542; validation 377,473; test 377,474. | Khong stratify Label da lop. |
| SGD Logistic baseline | StandardScaler partial_fit tren train, SGD log_loss 3 epoch, threshold sweep tren validation. | Best F1 threshold 0.028 tren validation. | Khong chon threshold tren test. |
| HGB baseline | HistGradientBoostingClassifier, train sample 500,000, threshold 0.5, no scaler. | Train sample 415,586 BENIGN va 84,414 ATTACK; `n_iter_=184`. | HGB validation cao nhung can doi chieu source-holdout. |
| Cac script danh gia | Compare validation models, source-holdout folds/summary, final locked test. | Final test model SHA-256 trong metadata. | Final test khong dung de sua model sau khi xem metric. |

## Chuong 4: Kich ban thuc nghiem va ket qua

| Muc | Noi dung phai viet | Bang/Hinh | So lieu chinh va ghi chu |
| --- | --- | --- | --- |
| Thiet lap thuc nghiem | Dependency, scikit-learn 1.9.0, feature contract 69. | Bang moi truong. | Dung metadata, khong load model lai de viet report. |
| Validation model comparison | Dummy, SGD 0.50, SGD best_f1 0.028, HGB 0.50. | Validation comparison, error count. | HGB validation F1 0.998149, FP 149, FN 87; SGD best_f1 F1 0.799559. |
| 4.x. Minh chứng trước và sau khi áp dụng giải pháp | Before = Dummy majority va SGD Logistic. After = HGB. Before/after chi dung cung validation split. Final test khong dung de select/adjust model. Source-holdout dung de show limitations. | Bang before/after validation. | Dummy recall ATTACK 0; HGB validation F1 0.998149. |
| Kich ban 1: Hoạt động BENIGN bình thường | Danh gia false positive tren luu luong binh thuong. | BENIGN-only evidence, final confusion matrix. | Monday holdout 351,409 BENIGN, FP 99, FPR 0.000282; final BENIGN test FP 124, FPR 0.000395. |
| Kich ban 2: Hành vi vi phạm hoặc lưu lượng ATTACK trong cùng cơ chế random stratified split | Danh gia ATTACK trong cung co che random split. | Final metrics, validation vs test. | Final test TN 313,622, FP 124, FN 104, TP 63,624, F1 0.998211, MCC 0.997848. |
| Kich ban 3: Tình huống sự cố do distribution shift hoặc nguồn lưu lượng khác training, được mô phỏng bằng source-holdout | Mo phong distribution shift bang source-holdout. | 8 folds, unseen attack, aggregate. | Source-holdout micro Recall 0.205295, F1 0.325827, FPR 0.011142. Khong goi la complete zero-day detection. |
| Timing/throughput/model size | So sanh chi phi tinh toan. | Efficiency table. | Final test throughput 53,608.59 flows/s; throughput phu thuoc may va cach doc file. |

### Khung chi tiet cho ba kich ban

| Kich ban | Thiet lap | Du lieu dau vao | Hanh vi kiem thu | Bien phap phong thu | Metric | Minh chung truoc | Minh chung sau | Han che |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hoạt động BENIGN bình thường | HGB threshold 0.5, SourceFile chi dung phan tich. | Monday benign-only holdout va BENIGN trong final locked test. | Dua flow BENIGN vao model, kiem tra canh bao nham. | Cleaning, 69-feature contract, loai metadata khoi feature, theo doi FPR. | TN, FP, Specificity, FPR. | Dummy majority FP=0 nhung bo sot tat ca ATTACK; SGD Logistic la baseline truoc HGB tren validation. | HGB validation va final BENIGN test co FPR thap. | Khong phai live traffic; Monday holdout khong thay the final test. |
| Hành vi vi phạm hoặc lưu lượng ATTACK trong cùng cơ chế random stratified split | 70/15/15 stratify BinaryLabel, threshold HGB khoa 0.5. | Validation cho before/after; final locked test cho xac nhan sau khi khoa. | Du doan ATTACK tren split cung co che random. | HGB phi tuyen, cleaning conflict/duplicate, metadata chong leakage. | TP, FN, Recall, F1, MCC, ROC-AUC, AP. | Dummy majority va SGD Logistic tren validation. | HGB tren validation va final locked test. | Random split co the chia se phan bo SourceFile, khong chung minh tong quat hoa sang nguon moi. |
| Tình huống sự cố do distribution shift hoặc nguồn lưu lượng khác training, được mô phỏng bằng source-holdout | Leave-one-source-out tren train split. | `reports/source_holdout/*`, khong dung validation/test cho fold. | Train tren cac SourceFile con lai, evaluate tren holdout source. | SourceFile chi dung de chia nhom; unseen attack label bao cao rieng. | Recall/F1 ATTACK, FPR, missed rows, unseen detection rate. | Random validation/test cao la boi canh truoc khi kiem tra shift. | Source-holdout cho thay recall giam manh o nhieu fold. | Mo phong distribution shift, khong phai zero-day detection hoan chinh va khong phai final test. |

## Chuong 5: Danh gia an ninh, rui ro va kha nang trien khai

| Muc | Noi dung phai viet | Bang/Hinh | Ghi chu |
| --- | --- | --- | --- |
| Nhan xet ket qua | HGB cao tren random validation/test; source-holdout cho thay suy giam khi nguon/label thay doi. | Random vs source-holdout. | Khong cong metric giua final test va source-holdout. |
| Phan tich rui ro | Ma tran tai san, moi de doa, lo hong, hau qua, kha nang, anh huong, rui ro, kiem soat, minh chung. | Risk matrix. | Can gan voi mon An ninh mang. |
| Kha nang trien khai | Pipeline batch/offline, feature extractor tuong thich CICIDS2017, drift monitoring, threshold governance. | So do NIDS de xuat. | Khong tuyen bo he thong da san sang trien khai thuc te. |
| Han che | Chi CICIDS2017, random split chia se phan bo nguon, near-duplicate, threshold 0.5 chua chac hop moi moi truong. | Limitations/future work. | Than trong voi label it mau nhu Heartbleed, Infiltration, SQL Injection. |

## Ket luan va huong phat trien

| Muc | Noi dung phai viet | So lieu/ghi chu |
| --- | --- | --- |
| Ket luan | Da xay dung pipeline du lieu, train baseline, validation comparison, source-holdout va final test. | Final locked test HGB F1 0.998211, MCC 0.997848; source-holdout micro F1 0.325827. |
| Huong phat trien | Dataset ngoai, day/source split nghiem ngat hon, calibration threshold, online feature extraction, drift monitoring, giai thich mo hinh. | Huong phat trien duoc de xuat tu cac han che da quan sat va chua phai chuc nang da trien khai. |

## Phu luc

- Phu luc A: Full 69 features.
- Phu luc B: Full Label/SourceFile distribution.
- Phu luc C: SGD threshold recommendations.
- Phu luc D: Source-holdout chi tiet.
- Phu luc E: Model hash/artifact va commit history.

## Tai lieu tham khao

### Tai lieu hoc thuat ben ngoai

- Can bo sung nguon ve IDS/NIDS, CICIDS2017, Logistic Regression/SGD, HistGradientBoosting va metrics.
- Nguon hoc thuat dung cho nen tang khoa hoc, thuat toan va tieu chi danh gia.
- Internal code/artifacts khong thay the academic references.

### Tai lieu noi bo project/artifacts

- `README.md`, `.gitignore`, `requirements.txt`.
- `src/data/*.py`, `src/models/*.py`, `src/evaluation/*.py`.
- `reports/*.csv`, `reports/*.md`, `reports/figures/*.png`, `reports/source_holdout/*`, `reports/final_test/*`.
- `models/*metadata*.json` va SHA-256 model trong metadata.

## Ghi chu don vi so lieu audit va cleaning

- `missing_values` va `positive_infinity` trong audit co the la value/cell counts tu audit report.
- `removed_nan_or_infinite` la row count removed trong cleaning.
- Khong dung cac gia tri tren nhu cung mot don vi.
- Duplicate audit per CSV khac voi global exact duplicate after cleaning.
- Khong thay doi experimental numbers.

## Ma tran rui ro de xuat

| Tai san | Moi de doa | Lo hong | Hau qua | Kha nang | Anh huong | Rui ro | Kiem soat | Minh chung |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dataset | Loi/missing/inf/duplicate/conflict. | CICIDS2017 co NaN/inf/duplicate va loi ky tu Web Attack. | Model hoc sai hoac metric lech. | Trung binh | Cao | Cao | Cleaning toan cuc, conflict removal, duplicate removal. | `reports/dataset_cleaning_summary.csv` |
| Test split | Leakage vao training/tuning. | De dung test de chon threshold/model. | Metric final mat y nghia. | Trung binh | Cao | Cao | Khoa model/threshold truoc test, metadata flags. | `reports/final_test/hgb_test_metadata.json` |
| Model artifact | Ghi de hoac sai artifact. | Joblib co the bi ignore trong Git. | Kho tai lap khi chuyen may. | Trung binh | Trung binh | Trung binh | Metadata, SHA-256, feature contract. | `reports/final_test/hgb_test_metadata.json` |
| Feature contract | Sai thu tu/cot feature. | Label/BinaryLabel/SourceFile co the bi dua nham vao model. | Data leakage hoac predict sai. | Trung binh | Cao | Cao | `final_feature_columns.txt`, checks trong scripts. | `reports/final_feature_columns.txt`, `src/models/*.py` |
| Bao cao ket qua | Dien giai phong dai. | Random test cao bi hieu la trien khai thuc te hoac zero-day. | Ket luan sai. | Cao | Cao | Cao | Tach random test va source-holdout, ghi han che. | `reports/final_test/*`, `reports/source_holdout/*` |
| He thong NIDS khi trien khai | Drift va traffic thuc te khac CICIDS2017. | Chua co dataset ngoai/live traffic. | FP/FN ngoai thuc te tang. | Cao | Cao | Cao | De xuat drift monitoring, danh gia ngoai, threshold governance. | Hien la de xuat, chua co report ngoai CICIDS2017. |

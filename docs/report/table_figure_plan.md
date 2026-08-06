# Ke hoach bang va hinh cho bao cao AI_NIDS

Nguyen tac: chi dung bang/hinh khi co file nguon trong repository. Hinh thiet ke nhu so do lab, pipeline hoac trien khai NIDS duoc phep ve nhu hinh minh hoa kien truc, nhung phai ghi ro la de xuat/thiet ke neu chua co trien khai. Cot `Mức ưu tiên` chi dung `CORE`, `APPENDIX`, `OPTIONAL`.

## A. Danh sach bang du kien

| ID | Bang du kien | Muc dich | Chuong | File du lieu nguon | Can tao/dang co | Mức ưu tiên | Ghi chu |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T-01 | Bang thuat ngu | Giai thich IDS/NIDS, flow, feature, Label, BinaryLabel, TP/FP/FN/TN. | Chuong 1 | `README.md`, `reports/final_feature_columns.txt` | Tao trong report. | APPENDIX | Dung khi can tiet kiem trang than bai. |
| T-02 | Raw CSV distribution | Mo ta quy mo ban dau theo file. | Chuong 1, 3 | `reports/dataset_audit_summary.csv` | Tao trong report. | OPTIONAL | Co the lap voi cleaning before/after. |
| T-03 | Cleaning before/after | Chung minh raw -> clean. | Chuong 3 | `reports/dataset_cleaning_summary.csv`, `reports/label_distribution_before_after.csv` | Tao trong report. | CORE | Bang loi du lieu va so dong sau moi buoc. |
| T-04 | Dropped columns | Liet ke constant zero columns va `Fwd Header Length.1`. | Chuong 2, 3 | `reports/dataset_cleaning_summary.csv` | Tao trong report. | OPTIONAL | Khong noi `Destination Port` bi loai. |
| T-05 | Removed rows by reason | Phan tich dong bi loai theo reason/Label. | Chuong 3 | `reports/removed_rows_by_reason.csv` | Tao bang rut gon. | CORE | Chi tiet theo Label co the dua phu luc. |
| T-06 | Full 69 features | Chung minh feature contract. | Phu luc | `reports/final_feature_columns.txt` | Tao trong phu luc. | APPENDIX | Giu dung thu tu. |
| T-07 | Split distribution | Trinh bay train/validation/test 70/15/15. | Chuong 2, 4 | `reports/split_summary.csv` | Tao trong report. | CORE | Validation 377,473; test 377,474. |
| T-08 | Full label distribution | Liet ke Label theo split. | Phu luc | `reports/split_label_distribution.csv` | Tao trong phu luc. | APPENDIX | Khong dung Label da lop lam feature. |
| T-09 | Full SourceFile distribution | The hien SourceFile theo split. | Phu luc | `reports/split_source_distribution.csv` | Tao trong phu luc. | APPENDIX | Dung de giai thich han che random split. |
| T-10 | Model configuration | So sanh Dummy, SGD, HGB. | Chuong 3, 4 | `src/models/*.py`, `models/*metadata*.json` | Tao trong report. | CORE | Dummy khong co classification threshold. |
| T-11 | Validation comparison | So sanh 4 cau hinh validation. | Chuong 4 | `reports/validation_model_comparison.csv` | Da co markdown/csv. | CORE | Before/after chinh tren cung validation split. |
| T-12 | Validation efficiency | Timing, throughput, model size. | Chuong 4 | `reports/validation_model_efficiency.csv` | Tao neu can. | OPTIONAL | Co NaN cho Dummy/model size. |
| T-13 | Detailed threshold recommendations | Best_f1, recall_90, balanced_security cua SGD. | Phu luc | `reports/sgd_threshold_recommendations.csv` | Tao trong phu luc. | APPENDIX | Khong dung de chon HGB final test. |
| T-14 | Train SourceFile summary | Chuan bi source-holdout. | Chuong 4 | `reports/train_source_summary.csv` | Tao neu can. | OPTIONAL | Monday benign-only. |
| T-15 | Eight source-holdout folds | Trinh bay 8 fold va metric chinh. | Chuong 4 | `reports/source_holdout/source_holdout_fold_summary.csv` | Tao trong report. | CORE | Khong goi la final test. |
| T-16 | Unseen attack detection | The hien gioi han generalization theo attack label. | Chuong 4, 5 | `reports/source_holdout/unseen_attack_detection_summary.csv` | Tao trong report. | CORE | Khong goi la zero-day detection hoan chinh. |
| T-17 | Source-holdout aggregate | Tom tat micro/macro source-holdout. | Chuong 4, 5 | `reports/source_holdout/source_holdout_aggregate_metrics.csv` | Tao trong report. | CORE | Khong cong voi final test. |
| T-18 | Random validation vs source-holdout | So sanh hai thiet ke danh gia. | Chuong 5 | `reports/source_holdout/random_vs_source_holdout_comparison.csv` | Tao neu can. | OPTIONAL | Tranh dien giai nhu cung mot test. |
| T-19 | Final test metrics | Ket qua final locked test. | Chuong 4 | `reports/final_test/hgb_test_metrics.csv` | Tao trong report. | CORE | Threshold 0.5, dung mot lan. |
| T-20 | Final confusion matrix | TN/FP/FN/TP final test. | Chuong 4 | `reports/final_test/hgb_test_confusion_matrix.csv` | Tao trong report. | CORE | Khong can prediction raw. |
| T-21 | Full per-label final test | Chi tiet tung Label tren final test. | Phu luc | `reports/final_test/hgb_test_per_label_metrics.csv` | Tao trong phu luc. | APPENDIX | Than trong voi label it mau. |
| T-22 | Validation vs test | So sanh HGB validation va final locked test. | Chuong 4, 5 | `reports/final_test/hgb_validation_vs_test.csv` | Tao trong report. | CORE | Test khong dung de tuning. |
| T-23 | Leakage metadata | Chung minh khong dung test cho training/tuning/model selection. | Chuong 2, 5 | `reports/final_test/hgb_test_metadata.json` | Tao trong report. | CORE | Flags test false, threshold locked true. |
| T-24 | Model hash/artifact | Truy vet artifact dung cho final test. | Phu luc | `reports/final_test/hgb_test_metadata.json` | Tao trong phu luc. | APPENDIX | Hash: `553cb984c9c73d915afcce284a956092260af67e55013e2bdd175573ec13a050`. |
| T-25 | Risk matrix | Gan voi yeu cau mon An ninh mang. | Chuong 5 | `src/`, `reports/`, `.gitignore`, `requirements.txt` | Tao trong report. | CORE | Khong claim da trien khai neu chi la de xuat. |
| T-26 | Three test scenarios | Tong hop setup/input/behavior/defense/before/after/acceptance. | Chuong 4 | `reports/source_holdout/*`, `reports/final_test/*`, `reports/validation_model_comparison.csv` | Tao trong report. | CORE | Gom 3 scenario dung loai. |
| T-27 | Limitations and future work | Tach han che va huong phat trien. | Chuong 5, Ket luan | `reports/final_test/*`, `reports/source_holdout/*`, `README.md` | Tao trong report. | CORE | Future work la de xuat tu han che da quan sat. |
| T-28 | Commit history | Truy vet moc phat trien. | Phu luc | `git log --oneline` | Tao trong phu luc. | APPENDIX | Khong can dai trong than bai. |

## B. Danh sach hinh du kien

| ID | Hinh du kien | Muc dich | Chuong | File du lieu nguon | Can tao/dang co | Mức ưu tiên | Ghi chu |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F-01 | So do vat ly/lab | Windows host, Python venv, CICIDS2017, source code, model artifact, reports. | Chuong 2 | Design figure | Can tao. | CORE | Lab offline, no real network attack. |
| F-02 | So do logic pipeline | Audit -> Cleaning -> Split -> Train baseline -> Validation -> Source-holdout -> Final locked test -> Report. | Chuong 2 | `src/` | Can tao. | CORE | Physical va logic diagrams deu co trong plan. |
| F-03 | So do trien khai NIDS de xuat | Flow collector, Feature extractor, HGB model, Alert/log, Dashboard/SIEM. | Chuong 5 | `README.md`, final test summary | Can tao. | CORE | Proposed architecture, not realtime implemented. |
| F-04 | Dataset processing flow | Minh hoa cleaning va split. | Chuong 3 | `reports/dataset_cleaning_summary.csv` | Can tao. | CORE | Co row counts theo buoc. |
| F-05 | Class distribution | BENIGN/ATTACK theo split. | Chuong 2, 4 | `reports/split_summary.csv` | Can tao. | CORE | Khong can doc Parquet. |
| F-06 | SGD threshold Precision/Recall/F1 | Trade-off SGD threshold. | Phu luc | `reports/sgd_threshold_sweep.csv` | Da co PNG. | APPENDIX | Lap voi validation comparison. |
| F-07 | SGD threshold FPR/Recall | FPR va Recall theo threshold. | Phu luc | `reports/sgd_threshold_sweep.csv` | Da co PNG. | APPENDIX | Khong lien quan final HGB tuning. |
| F-08 | SGD low threshold range | Zoom vung threshold thap. | Phu luc | `reports/sgd_threshold_sweep.csv` | Da co PNG. | APPENDIX | Dung khi can giai thich SGD. |
| F-09 | Validation model comparison | Before/after: Dummy/SGD vs HGB. | Chuong 4 | `reports/validation_model_comparison.csv` | Da co PNG. | CORE | Core before/after evidence. |
| F-10 | Validation error count | So sanh FP/FN validation. | Chuong 4 | `reports/validation_model_comparison.csv` | Da co PNG. | CORE | Symlog hien thi ca 0. |
| F-11 | Source-holdout recall/FPR | Recall giam theo holdout source. | Chuong 4 | source-holdout summary | Da co PNG. | CORE | Khong goi la final test. |
| F-12 | Unseen attack detection | Detection rate theo unseen attack label. | Chuong 4 | unseen attack summary | Da co PNG. | CORE | Than trong voi label it mau. |
| F-13 | Random validation vs source-holdout | So sanh hai thiet ke danh gia. | Phu luc/Chuong 5 | random_vs_source CSV | Da co PNG. | APPENDIX | Dung de nhan manh limitation neu can. |
| F-14 | Source-holdout error counts | FP/FN theo fold. | Chuong 4 | fold summary | Da co PNG. | OPTIONAL | Lap mot phan voi F-11. |
| F-15 | Validation vs test | HGB validation vs final locked test. | Chuong 4, 5 | `reports/final_test/hgb_validation_vs_test.csv` | Can tao neu can. | CORE | Khong dung de dieu chinh model. |
| F-16 | Final confusion matrix | Hinh TN/FP/FN/TP final test. | Chuong 4 | `reports/final_test/hgb_test_confusion_matrix.csv` | Can tao neu can. | CORE | Core figure neu bao cao can heatmap. |
| F-17 | Final per-label detection | Detection rate theo Label final test. | Phu luc | per-label final test CSV | Can tao neu can. | OPTIONAL | Label it mau can chu thich. |

## C. Kiem dem uu tien

- CORE tables: 15, nam trong muc tieu 13-16 CORE tables.
- CORE figures: 11, nam trong muc tieu 9-11 CORE figures.
- Cac muc con lai la APPENDIX/OPTIONAL de giu noi dung chinh 24-28 trang va van dap ung minimum 20 pages.

## D. Ba kich ban kiem thu trong bao cao

| Kich ban | Nguon minh chung | Metric trong tam | Before evidence | Defense/control | After evidence | Acceptance criteria | Bang/Hinh lien quan | Dien giai bat buoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hoạt động BENIGN bình thường | `reports/source_holdout/source_holdout_fold_summary.csv`, final per-label CSV | TN, FP, Specificity, FPR | Dummy FP=0 nhung recall ATTACK=0; SGD validation la baseline truoc HGB. | Cleaning, 69-feature contract, loai Label/BinaryLabel/SourceFile khoi feature. | HGB validation/final BENIGN test va Monday benign-only holdout. | Bao cao FPR thap va so FP that, khong hy sinh ATTACK recall nhu Dummy. | T-11, T-20, T-26, F-09, F-16 | Monday khong phai final test. |
| Hành vi vi phạm/lưu lượng ATTACK | HGB validation metrics, final test metrics, per-label final test | TP, FN, Recall, F1, MCC | Dummy majority va SGD Logistic tren cung validation split. | HGB threshold 0.5 khoa truoc final test, metadata leakage flags. | HGB validation va final locked random test. | Confusion matrix tong bang rows, metric nam trong mien hop le, test khong dung tuning. | T-11, T-19, T-20, T-22, T-26, F-09, F-15, F-16 | Final test khong phai zero-day. |
| Sự cố distribution shift/source-holdout | source-holdout fold, unseen attack va aggregate reports | Recall/F1 giam, FPR, missed rows, unseen detection | Random validation/test la boi canh truoc khi kiem tra shift; khong dung test cho fold. | SourceFile chi dung de chia nhom; holdout tung source; unseen labels bao cao rieng. | Source-holdout aggregate va per-fold/per-label reports. | Neu fold chi BENIGN thi dung de do FPR; mixed fold do Recall/F1; khong ket luan qua muc. | T-15, T-16, T-17, T-26, F-11, F-12 | Mo phong distribution shift, khong phai zero-day detection hoan chinh. |

## E. Cau truc risk matrix de xuat

| Tai san | Moi de doa | Lo hong | Hau qua | Kha nang | Anh huong | Rui ro | Kiem soat | Minh chung |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dataset | Loi/missing/inf/duplicate/conflict. | Raw CICIDS2017 co van de chat luong. | Model sai lech. | Trung binh | Cao | Cao | Cleaning global. | `reports/dataset_cleaning_summary.csv` |
| Test split | Leakage vao tuning. | Dung test de chon threshold/model. | Metric final mat y nghia. | Trung binh | Cao | Cao | Metadata flags va locked threshold. | final test metadata |
| Feature contract | Metadata leakage. | Label/BinaryLabel/SourceFile bi dua vao model. | Ket qua ao. | Trung binh | Cao | Cao | Feature list va script checks. | `reports/final_feature_columns.txt` |
| Artifact | Dung nham model. | Joblib co the khong tracked. | Kho tai lap. | Trung binh | Trung binh | Trung binh | Metadata + SHA-256. | final metadata |
| Deployment | Drift/live traffic khac dataset. | Chua co live traffic/dataset ngoai. | FP/FN tang. | Cao | Cao | Cao | De xuat drift monitoring va danh gia ngoai. | Limitation reports |

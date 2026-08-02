# Validation Model Comparison

| Model | Threshold | Accuracy | Precision | Recall | F1 | FPR | MCC | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy_majority | N/A | 0.8312 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 63727 |
| sgd_logistic_threshold_0.50 | 0.5000 | 0.9262 | 0.9752 | 0.5778 | 0.7256 | 0.0030 | 0.7176 | 938 | 26908 |
| sgd_logistic_threshold_0.028 | 0.0280 | 0.9302 | 0.7761 | 0.8245 | 0.7996 | 0.0483 | 0.7579 | 15160 | 11184 |
| hist_gradient_boosting_threshold_0.50 | 0.5000 | 0.9994 | 0.9977 | 0.9986 | 0.9981 | 0.0005 | 0.9978 | 149 | 87 |

Notes:
- SGD threshold 0.028 is selected by best F1 on validation.
- HGB evaluated on random stratified validation split.
- These results do not prove generalization to new day/source.
- Test split not used.

# Models

Produced by `python src/train.py` (results in `assets/metrics.json`).

| File | Content | In the repo |
|---|---|---|
| `xgboost_3classes.json` | XGBoost classifier (2053 inputs: 2048 ResNet50 features + Age, MMSE, Sex, nWBV, eTIV) | yes (1.3 MB) |
| `clinical_imputer.joblib` | Mean imputer for Age, MMSE, nWBV, eTIV | yes |
| `random_forest_3classes.joblib` | Random Forest classifier | no (about 107 MB): run `src/train.py` |

Input column order: `[img_0 ... img_2047, Age, MMSE, Sex (F=0, M=1), nWBV, eTIV]`.
Output classes: 0 = CDR 0, 1 = CDR 0.5, 2 = CDR >= 1.

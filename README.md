# Early Alzheimer's Diagnosis Support Tool

**Dementia stage classification from brain MRI and clinical data (OASIS-1)**

Classifies the dementia stage of OASIS-1 subjects (CDR 0, 0.5 or ≥ 1) by combining ResNet50 embeddings
of 2D brain MRI slices with five clinical variables. On 39 subjects never seen during training,
XGBoost reaches **77.91% accuracy** and a **macro F1 of 0.70**.

![Confusion matrices](assets/confusion_matrices.png)

## Highlights

- **Hybrid pipeline:** 86,437 MRI slices turned into 2048-d embeddings with a frozen ResNet50 (about 19 min on a
  laptop RTX 3050 Ti), then combined with age, MMSE, sex, nWBV and eTIV into 2053 features per slice.
- **Data leakage found and fixed:** a first split made slice by slice gave 95–100% accuracy because slices of the
  same subject were in both train and test sets. Splitting by subject gives realistic scores (61–67% on 4 classes).
- **XGBoost vs Random Forest:** 77.91% accuracy and macro F1 0.70 for XGBoost, against 71.18% and 0.36 for
  Random Forest, which almost never detects the CDR ≥ 1 class (recall 0.02).
- **One-vs-rest ROC AUC (XGBoost):** 0.90 (CDR 0), 0.77 (CDR 0.5), 0.98 (CDR ≥ 1).
- **Reproducible:** `src/train.py` reproduces the notebook results exactly (same split, same seeds).

## Architecture

```mermaid
flowchart LR
    A["MRI slices<br/>OASIS-1, 2D JPG"] --> B["Resize 224x224<br/>ResNet50 preprocessing"]
    B --> C["ResNet50, ImageNet weights<br/>frozen, global avg pooling"]
    C --> D["2048 image features"]
    E["Clinical table<br/>Age, MMSE, Sex, nWBV, eTIV"] --> F["Mean imputation<br/>sex encoding"]
    D --> G["Concatenation<br/>2053 features per slice"]
    F --> G
    G --> H["Split by subject<br/>StratifiedGroupKFold"]
    H --> I["Random Forest<br/>balanced class weights"]
    H --> J["XGBoost<br/>balanced sample weights"]
    I --> K["3 classes<br/>CDR 0 / 0.5 / ≥ 1"]
    J --> K
```

## Method

1. **Data.** The slices come from a public 2D version of OASIS-1 (see [data/README.md](data/README.md)). Each file
   name starts with the subject ID, which links every slice to the clinical table. Only subjects with a CDR score are
   kept: 47,580 slices from 200 subjects.
2. **Image features.** Each slice goes through ResNet50 pre-trained on ImageNet, without its classification head.
   A frozen backbone costs one forward pass per slice, so the 86,437 slices are processed once on a laptop GPU
   and the classifiers are then trained on CPU from the saved features.
3. **Clinical features.** Age, MMSE, sex, normalized whole-brain volume (nWBV) and estimated total intracranial
   volume (eTIV). A correlation analysis (notebook 02) shows that MMSE is strongly linked to CDR (−0.76) and eTIV
   only weakly (0.06). Missing values are filled with the mean.
4. **Target.** The 4 CDR levels are merged into 3 classes (CDR 1 and CDR 2 together), because CDR 2 has only 488
   slices and the 4-class models could not learn the smallest classes (macro F1 0.26 for Random Forest in
   experiment 2).
5. **Evaluation.** `StratifiedGroupKFold` grouped by subject: the 39 test subjects have no slice in the training set.
   The first of 5 folds is used as the test set.
6. **Class imbalance.** Balanced class weights (Random Forest) and balanced sample weights (XGBoost). SMOTE was
   also tried and did not help (experiment 3).

## Results

Test set: 9,333 slices from 39 subjects (29 CDR 0, 7 CDR 0.5, 3 CDR ≥ 1). Source:
[assets/metrics.json](assets/metrics.json) and [notebooks/02_training.ipynb](notebooks/02_training.ipynb).

| Model | Accuracy | Macro F1 | Recall CDR 0 / 0.5 / ≥ 1 | ROC AUC CDR 0 / 0.5 / ≥ 1 |
|---|---|---|---|---|
| Random Forest (200 trees) | 71.18% | 0.36 | 0.92 / 0.18 / 0.02 | 0.83 / 0.71 / 0.92 |
| **XGBoost** (200 trees, depth 6) | **77.91%** | **0.70** | 0.85 / 0.39 / 1.00 | 0.90 / 0.77 / 0.98 |

![ROC curves](assets/roc_curves.png)

In the XGBoost feature importance, the most important feature is an image feature, MMSE comes second, and
the 8 others in the top 10 are image features. In the Random Forest, the five clinical variables come first
(`top_10_features` in [assets/metrics.json](assets/metrics.json)).

### How the project evolved

| Step | Split | Classes | Model | Accuracy | Notebook |
|---|---|---|---|---|---|
| 1 | by slice (leak) | 4 | Random Forest / XGBoost | 95% / 100% (invalid) | [experiments/1](notebooks/experiments/1_slice_level_split_leakage.ipynb) |
| 2 | by subject | 4 | Random Forest / XGBoost | 61.06% / 67.07% | [experiments/2](notebooks/experiments/2_subject_level_split_4_classes.ipynb) |
| 3 | by subject + SMOTE | 4 | Random Forest | 63% (macro F1 0.30) | [experiments/3](notebooks/experiments/3_smote_4_classes.ipynb) |
| 4 | by subject | 2 (CDR 0 vs > 0) | Random Forest | 77.47% | [experiments/4](notebooks/experiments/4_binary_non_demented_vs_demented.ipynb) |
| Final | by subject | 3 | Random Forest / XGBoost | 71.18% / 77.91% | [02_training](notebooks/02_training.ipynb) |

Steps 2–4 use another test fold than the final model, so they show the trend rather than an exact comparison.

## Lessons learned and limitations

- **Split by subject, not by image.** The near-perfect first scores came from slices of the same brain on both
  sides of the split: with the slice-level split, all 200 test subjects also had slices in the training set
  (experiment 1). This is the main lesson of the project.
- **Small test set.** 39 subjects, only 3 of them with CDR ≥ 1: the recall of 1.00 on that class relies on 3 people.
  Results come from a single fold; a 5-fold mean and standard deviation would be more reliable.
- **Very mild dementia stays hard:** F1 0.39 for CDR 0.5, the clinically most interesting class.
- **MMSE is an input.** It is a cognitive test strongly correlated with CDR, so the model is not an imaging-only
  model. No image-only or clinical-only baseline was run, so the gain from each source is not measured.
- **Predictions are per slice**, not per subject; grouping the slices of a subject (e.g. majority vote) would be
  closer to a real diagnosis.
- The mean imputer is fitted on all subjects before the split, a small leak of information from the test set.
- Frozen ImageNet features on 2D slices; no fine-tuning and no 3D model. This is a study project, not a medical tool.

## How to run

Python 3.10 (TensorFlow 2.10).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1. Download the data into data/raw/ (see data/README.md), then check it
python src/check_dataset.py

# 2. ResNet50 features (about 19 min on an RTX 3050 Ti; add --limit 64 for a quick test)
python src/extract_features.py

# 3. Train and evaluate both models; writes models/, assets/metrics.json and the figures
python src/train.py
```

The notebooks in `notebooks/` contain the same steps with their outputs.

## Project structure

```
├── src/
│   ├── check_dataset.py        # links MRI slices to the clinical table
│   ├── extract_features.py     # ResNet50 embeddings + clinical variables per slice
│   └── train.py                # subject-level split, Random Forest and XGBoost, metrics and figures
├── notebooks/
│   ├── 01_feature_extraction.ipynb
│   ├── 02_training.ipynb       # correlation analysis, PCA, training (source of the results)
│   └── experiments/            # earlier experiments: leakage, 4 classes, SMOTE, binary
├── assets/                     # metrics.json, confusion matrices, ROC curves
├── models/                     # XGBoost model and imputer (Random Forest not versioned, 107 MB)
├── data/README.md              # how to download the data
├── requirements.txt
└── LICENSE
```

## Data and acknowledgements

Data were provided by OASIS-1: Cross-Sectional (Washington University in St. Louis). Principal Investigators:
D. Marcus, R. Buckner, J. Csernansky, J. Morris; P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910,
P20 MH071616, U24 RR021382.

Reference: Marcus et al. (2007), *Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI data in
young, middle aged, nondemented, and demented older adults*, Journal of Cognitive Neuroscience, 19(9), 1498-1507.
Download instructions in [data/README.md](data/README.md).

## Author

Mohamed Amane

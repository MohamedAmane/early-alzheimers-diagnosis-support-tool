# Data

No data is stored in this repository. Both sources below are public and derived from
**OASIS-1** (Open Access Series of Imaging Studies, cross-sectional MRI data),
released by Washington University in St. Louis.

## 1. MRI slices

Pre-processed 2D version of the OASIS-1 scans: 86,437 JPG slices in 4 folders.
Download it from Kaggle ("OASIS Alzheimer's Detection", by Ninad Aithal):
<https://www.kaggle.com/datasets/ninadaithal/imagesoasis>

```
data/raw/images/
├── Non Demented/          67,222 slices
├── Very mild Dementia/    13,725 slices
├── Mild Dementia/          5,002 slices
└── Moderate Dementia/        488 slices
```

The folder names are not used as labels. Each file name starts with the subject ID
(`OAS1_0028_MR1_mpr-1_101.jpg` -> `OAS1_0028_MR1`), which links the slice to the clinical table.

## 2. Clinical table

`oasis_cross-sectional.csv` (436 subjects: ID, sex, age, MMSE, CDR, eTIV, nWBV, ...), from the
official OASIS website <https://sites.wustl.edu/oasisbrains/> (OASIS-1), also mirrored on Kaggle
(<https://www.kaggle.com/datasets/jboysen/mri-and-alzheimers>). Save it as
`data/raw/oasis_cross-sectional.csv`.

## 3. Check and generated files

```bash
python src/check_dataset.py        # every slice should be linked to a subject
python src/extract_features.py     # writes data/features/X_features_oasis.npy (~700 MB) and y_labels_oasis.csv
```

## Citation

Marcus, D. S., Wang, T. H., Parker, J., Csernansky, J. G., Morris, J. C., & Buckner, R. L. (2007).
Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI data in young, middle aged,
nondemented, and demented older adults. *Journal of Cognitive Neuroscience*, 19(9), 1498-1507.

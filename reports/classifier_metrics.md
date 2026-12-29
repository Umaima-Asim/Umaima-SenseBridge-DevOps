# Classifier metrics (Packet 5)

Generated: 23 Dec 2026 12:25
Data: `models/landmarks.csv`, 23853 samples (dropped 0 with NaN), 10 letters.
Split: stratified 80/20, random_state=42. Train 19082 / test 4771.
Tuning: 5-fold stratified CV on the training split only.

**Limitation:** the Kaggle dataset has no person IDs, so a person-level split is not possible. Images from the same signer may appear in both train and test, which can make the numbers optimistic. Live accuracy on new signers is measured separately in `reports/live_test.md`.

## Samples per letter

| Letter | Samples |
|---|---:|
| A | 2182 |
| B | 2202 |
| C | 1962 |
| D | 2457 |
| E | 2307 |
| F | 2864 |
| G | 2428 |
| H | 2373 |
| I | 2379 |
| K | 2699 |

## Model comparison (test split, 20%)

| Model | Best hyperparameter | CV accuracy (train) | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---:|---:|---:|---:|---:|
| KNN (scaled) | k = 5 | 0.9937 | 0.9908 | 0.9907 | 0.9909 | 0.9908 |
| Decision Tree | max_depth = 15 | 0.9893 | 0.9878 | 0.9879 | 0.9879 | 0.9879 |

**Chosen model: KNN** (highest CV accuracy on the training split). Saved to `models/sign_model.joblib`.

## Hyperparameter search (CV accuracy on training split)

| KNN k | Mean CV accuracy | Std |
|---:|---:|---:|
| 5 | 0.9937 | 0.0012 |
| 7 | 0.9929 | 0.0014 |
| 9 | 0.9920 | 0.0016 |

| Decision Tree max_depth | Mean CV accuracy | Std |
|---:|---:|---:|
| 5 | 0.8893 | 0.0015 |
| 10 | 0.9890 | 0.0022 |
| 15 | 0.9893 | 0.0024 |
| None | 0.9893 | 0.0024 |

## Per-letter results: KNN (test split)

| Letter | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| A | 0.9977 | 0.9977 | 0.9977 | 436 |
| B | 0.9955 | 0.9977 | 0.9966 | 440 |
| C | 0.9849 | 1.0000 | 0.9924 | 392 |
| D | 0.9980 | 0.9919 | 0.9949 | 492 |
| E | 0.9807 | 0.9913 | 0.9860 | 461 |
| F | 0.9930 | 0.9948 | 0.9939 | 573 |
| G | 0.9758 | 0.9959 | 0.9857 | 486 |
| H | 0.9957 | 0.9789 | 0.9873 | 475 |
| I | 0.9914 | 0.9664 | 0.9787 | 476 |
| K | 0.9944 | 0.9944 | 0.9944 | 540 |

## Per-letter results: Decision Tree (test split)

| Letter | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| A | 0.9863 | 0.9931 | 0.9897 | 436 |
| B | 0.9909 | 0.9932 | 0.9921 | 440 |
| C | 0.9949 | 0.9923 | 0.9936 | 392 |
| D | 0.9878 | 0.9878 | 0.9878 | 492 |
| E | 0.9828 | 0.9892 | 0.9859 | 461 |
| F | 0.9896 | 0.9948 | 0.9922 | 573 |
| G | 0.9815 | 0.9835 | 0.9825 | 486 |
| H | 0.9873 | 0.9832 | 0.9852 | 475 |
| I | 0.9872 | 0.9727 | 0.9799 | 476 |
| K | 0.9907 | 0.9889 | 0.9898 | 540 |

## Confusion matrices

- `reports/confusion_knn.png`
- `reports/confusion_dt.png`

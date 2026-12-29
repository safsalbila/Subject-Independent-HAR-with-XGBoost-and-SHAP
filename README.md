# Subject-Independent Human Activity Recognition Using XGBoost with SHAP-Based Feature Interpretation

This project applies machine learning to Human Activity Recognition (HAR) using smartphone sensor data. XGBoost is used to classify six physical activities. The evaluation follows a subject-independent approach, where the model is tested on subjects that are not included in the training data. SHAP is used to interpret feature contributions to the model's predictions.

## Project Overview

The experiment uses the official data split provided by the **UCI Human Activity Recognition Using Smartphones** dataset.

| Component | Description |
|---|---|
| Training data | 7,352 observations from 21 subjects |
| Testing data | 2,947 observations from 9 unseen subjects |
| Input features | 561 time-domain and frequency-domain features |
| Target classes | 6 activities |
| Model | XGBoost |
| Validation | 5-fold GroupKFold based on subject IDs |
| Hyperparameter optimization | RandomizedSearchCV with 20 configurations |
| Model interpretability | XGBoost feature importance and SHAP TreeExplainer |

The subject-independent design ensures that data from the same subject does not appear in both the training and testing sets. This allows the evaluation to measure the model's ability to recognize activities performed by individuals it has not encountered during training.

## Dataset

This project uses the **UCI Human Activity Recognition Using Smartphones** dataset.

**Dataset source:**  
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

The dataset is not included in this repository. You must download it separately from the official UCI Machine Learning Repository.

### Dataset Setup

1. Download the dataset from the UCI website.
2. Create a `data/` directory in the repository's root directory.
3. Place the downloaded ZIP archive inside the `data/` directory.
4. Make sure the archive path matches the following structure:

```text
data/UCI HAR Dataset.zip
```

The notebook automatically extracts the archive. If the file name or location is different, update the `ZIP_PATH` variable in the notebook configuration section.

**Note:** The dataset is excluded from Git tracking to keep this repository lightweight. You do not need to upload the dataset to GitHub.

## Activity Classes

The model classifies six physical activities:

1. Walking
2. Walking Upstairs
3. Walking Downstairs
4. Sitting
5. Standing
6. Laying

## Methodology

The analysis workflow consists of the following steps:

1. Load the official training and testing partitions, including features, activity labels, and subject IDs.
2. Inspect missing values, duplicate observations, feature consistency, and potential subject overlap.
3. Perform exploratory data analysis on activity distributions, subject distributions, and feature correlations.
4. Optimize XGBoost hyperparameters using 5-fold GroupKFold. Subject IDs are used as grouping variables, with Macro-F1 as the optimization metric.
5. Evaluate the selected model on subjects from the official testing partition.
6. Analyze class-level performance and confusion matrices.
7. Interpret the model using built-in XGBoost feature importance and SHAP.
8. Evaluate model performance separately for each test subject.
9. Save the trained model and experiment metadata.

## Main Results

Based on the experiment outputs recorded in the notebook, the model achieved the following performance on the subject-independent test set.

| Metric | Result |
|---|---:|
| Accuracy | 95.05% |
| Balanced Accuracy | 94.92% |
| Macro Precision | 95.19% |
| Macro Recall | 94.92% |
| Macro-F1 | 95.01% |
| Weighted F1 | 95.04% |

The best reported GroupKFold validation Macro-F1 score was **0.9401**.

### Class-Level Performance

| Activity | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Walking | 94% | 99% | 97% |
| Walking Upstairs | 94% | 94% | 94% |
| Walking Downstairs | 99% | 93% | 96% |
| Sitting | 94% | 88% | 91% |
| Standing | 90% | 95% | 92% |
| Laying | 100% | 100% | 100% |

The results indicate that model performance varies across activity classes. Laying achieved the highest F1-score, while Sitting had a relatively lower recall. This suggests that some Sitting observations were more difficult for the model to identify correctly compared with other activities.

The reported values are based on the experiment outputs available in the notebook. Results may vary depending on the dataset, experimental configuration, and software versions.

## SHAP-Based Feature Interpretation

The SHAP analysis uses up to 500 randomly selected observations from the test set with a fixed random state. Global feature importance is calculated as the mean absolute SHAP value across the sampled observations and activity classes.

The following table presents the ten features with the highest mean absolute SHAP values in the experiment outputs.

| Feature | Mean Absolute SHAP |
|---|---:|
| `f053_tGravityAcc-min()-X` | 0.5848 |
| `f041_tGravityAcc-mean()-X` | 0.3586 |
| `f303_fBodyAcc-bandsEnergy()-1,8` | 0.3181 |
| `f010_tBodyAcc-max()-X` | 0.2455 |
| `f054_tGravityAcc-min()-Y` | 0.2128 |
| `f038_tBodyAcc-correlation()-X,Y` | 0.1789 |
| `f090_tBodyAccJerk-max()-X` | 0.1714 |
| `f057_tGravityAcc-energy()-X` | 0.1546 |
| `f451_fBodyGyro-maxInds-Z` | 0.1452 |
| `f275_fBodyAcc-max()-X` | 0.1429 |

Absolute SHAP values indicate the magnitude of a feature's contribution to the model output, not the direction of its influence. Class-specific SHAP summary plots provide additional information about the direction and distribution of feature contributions.

## Repository Structure

```text
subject-independent-har-xgboost-shap/
├── Subject_Independent_HAR_XGBoost_SHAP.ipynb
├── README.md
├── LICENSE
├── requirements.txt
└── .gitignore
```

The dataset is not stored in this repository. After downloading it, create the following local directory:

```text
data/
└── UCI HAR Dataset.zip
```

When executed, the notebook creates a `HAR_Results/` directory containing evaluation tables, visualizations, predictions, SHAP values, model files, and experiment metadata.

## Installation and Usage

Python 3.10 or later is recommended.

### 1. Clone the repository

```bash
git clone <YOUR-REPOSITORY-URL>
cd <REPOSITORY-NAME>
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows**

```bash
.venv\Scripts\activate
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download and prepare the dataset

Download the dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

Create a `data/` directory in the repository root and place the downloaded ZIP archive inside it:

```text
data/UCI HAR Dataset.zip
```

The dataset must be available locally before running the notebook. It is not included in the GitHub repository.

### 5. Run the notebook

```bash
jupyter lab
```

Open `Subject_Independent_HAR_XGBoost_SHAP.ipynb` and execute all cells sequentially, starting from the first cell.

## Reproducibility

The experiment uses the following settings:

- `RANDOM_STATE = 42`.
- Validation uses `GroupKFold(n_splits=5)` with subject IDs as grouping variables.
- Subjects in the official test partition are excluded from model training and hyperparameter selection.
- SHAP analysis uses up to 500 test observations with a fixed random state.
- The notebook saves the best model and experiment metadata in the `HAR_Results/` directory.

The reported metrics describe this particular experiment. Identical results are not guaranteed across different software versions and computing environments.

## Limitations

- The experiment uses pre-extracted features provided by the UCI dataset rather than extracting features directly from raw sensor signals.
- Evaluation is limited to the subjects and recording conditions represented in the dataset.
- SHAP interpretation explains the behavior of the trained model. It does not establish causal relationships between sensor features and physical activities.

## References

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN.

UCI Machine Learning Repository. *Human Activity Recognition Using Smartphones*. https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

## License

This project is licensed under the **MIT License**.

Copyright © 2026 Safira Khoirulanisa Salsabila.

You are free to use, copy, modify, and distribute the code in this repository under the terms of the MIT License.

See the [LICENSE](LICENSE) file for the full license text.

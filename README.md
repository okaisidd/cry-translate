# Cry-Translate

Cry-Translate is a machine-learning project for infant cry reason classification.
The repository is notebook-driven and trains multiple classical ML models on extracted audio features, then compares performance and runs inference on new cry recordings.

## Overview

The main workflow is implemented in `Cry Translate.ipynb`:

- Loads pre-extracted acoustic features from `donateacry-corpus_features_final.csv`
- Handles class imbalance with SMOTE
- Trains and tunes multiple classifiers with GridSearchCV
- Evaluates each model with confusion matrices and classification reports
- Builds an ensemble voting classifier
- Uses the trained scaler and best model to predict the label for a selected audio file

## Cry Classes

The notebook uses this label mapping:

- `0` -> `belly_pain`
- `1` -> `burping`
- `2` -> `discomfort`
- `3` -> `hungry`
- `4` -> `tired`

## Dataset and Files

- `donateacry-corpus_features_final.csv`
 	- Feature dataset used for training and evaluation
 	- Shape reported in notebook: `457 x 27`
 	- Includes 25 feature columns plus metadata/label columns
- `Dataset/`
 	- Contains sample cry audio files grouped by class folders (`belly pain`, `burping`, `discomfort`, `hungry`, `tired`)
 	- Used by the notebook inference section for feature extraction from raw audio (`.3gp` or `.wav`)
- `Cry Translate.ipynb`
 	- End-to-end training, evaluation, and prediction notebook

## Feature Set

The training CSV and notebook use 25 acoustic features, including:

- Amplitude envelope mean
- RMS mean
- Zero crossing rate mean
- STFT mean
- Spectral centroid, bandwidth, and contrast
- MFCC aggregate features
- Delta and delta-delta MFCC summaries
- Mel spectrogram mean
- Individual MFCC 1-13 means

The notebook also defines `extract_features(file_path)` to compute these features from raw audio and align with the training schema.

## Training Pipeline

1. Read CSV features into `X` and labels `y`
2. Clean numeric issues using `np.nan_to_num`
3. Split train/test with stratification (`test_size=0.2`, `random_state=42`)
4. Standardize using `StandardScaler`
5. Apply `SMOTE(random_state=42, k_neighbors=3)` on training data only
6. Tune each model with 5-fold `GridSearchCV`
7. Evaluate on held-out test data and produce confusion matrices

### Class Imbalance Handling

Class distribution before resampling is heavily skewed toward `hungry`:

- `belly_pain`: 16
- `burping`: 8
- `discomfort`: 27
- `hungry`: 382
- `tired`: 24

After SMOTE (training split), each class is balanced to 305 samples.

## Models Trained

- KNN
- Random Forest
- SVM
- Decision Tree
- XGBoost
- Soft Voting Classifier ensemble

## Reported Results (Notebook)

Test accuracy values captured from notebook output:

| Model | Test Accuracy | Best CV Accuracy |
|---|---:|---:|
| KNN | 0.4348 | 0.8905 |
| Random Forest | 0.8152 | 0.9823 |
| SVM | 0.7935 | 0.9836 |
| Decision Tree | 0.6957 | 0.8898 |
| XGBoost | 0.8261 | 0.9698 |
| Voting Classifier | 0.8261 | - |

Notebook summary line reports:

- Best model: `XGBoost` with accuracy `0.8261`

## Setup

Use Python 3.9+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install jupyter numpy pandas matplotlib seaborn librosa scikit-learn imbalanced-learn xgboost
```

## Run

```bash
jupyter notebook
```

Then open `Cry Translate.ipynb` and run cells top-to-bottom.

## Inference on New Audio

The notebook includes an inference section that:

- Scans `Dataset/` for audio files
- Extracts features from a selected file
- Scales features with the trained `scaler`
- Predicts cry class using `best_xgb`
- Prints predicted label and compares with folder-derived ground-truth label

Important:

- Update the hardcoded `selected_file_path` in the notebook to a valid path on your machine
- Ensure training cells are executed first so `scaler` and `best_xgb` are available

## Notes and Limitations

- The current training data is highly imbalanced; SMOTE helps but minority-class recall can still be weak
- Weighted metrics look strong because `hungry` dominates the test set
- The notebook currently stores workflow in one file rather than modular scripts

## Suggested Next Improvements

- Export trained pipeline (`scaler + model`) with versioned artifacts
- Add a standalone inference script (CLI)
- Add reproducible environment lock file (`requirements.txt` or `pyproject.toml`)
- Add per-class F1 optimization and macro-averaged model selection
- Add cross-validation reporting plots and experiment tracking

## License

See `LICENSE`.

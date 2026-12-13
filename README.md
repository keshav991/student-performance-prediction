# Student Performance Prediction System

A machine learning web application that predicts student final grades (G3) based on demographic, social, and academic attributes. Built with Streamlit, scikit-learn, and a Random Forest Regressor trained on the UCI Student Performance dataset.

---

## 🎯 Project Introduction

The **Student Performance Prediction System** is an end-to-end machine learning project that predicts Portuguese secondary school students' final Portuguese language grades (G3, on a 0–20 scale). The system leverages the [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance), which contains 649 student records with 33 attributes covering demographics, family background, school-related features, and lifestyle factors.

The objective is to measure how well a model can estimate G3 without previous grades and to explain the errors. This is a college demonstration with modest predictive power. Use fictional inputs and avoid decisions about individual students.

Start with [Colab_Demo.ipynb](Colab_Demo.ipynb) for the presentation. See [local setup](#local-setup) and [Google Colab](#google-colab) below.

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Interactive Web UI** | Streamlit-based form for real-time grade prediction |
| **30 Input Attributes** | Comprehensive student profile covering demographics, academics, family, and lifestyle |
| **6 Engineered Features** | Domain-informed feature engineering for improved predictive power |
| **Random Forest Model** | Optimized ensemble model (n_estimators=300, max_depth=7, min_samples_leaf=4, min_samples_split=10) |
| **Preprocessing Pipeline** | ColumnTransformer with StandardScaler (numerical) + OneHotEncoder (categorical) |
| **Model Persistence** | Joblib serialization for fast inference loading |
| **Integration Testing** | Automated verification of feature engineering + prediction pipeline |
| **Cross-Validation** | 5-fold CV with multiple metrics (MAE, MSE, RMSE, R²) |
| **Hyperparameter Tuning** | GridSearchCV with 108 forest candidates |

---

## Technology stack

Use Python 3.12, uv or pip and [requirements.txt](requirements.txt). Pandas and NumPy handle tables and arrays. Scikit-learn and SciPy support preprocessing and regression. Joblib restores the pipeline. Matplotlib and Seaborn support plots. Jupyter, IPython and ipywidgets provide the interactive notebook. Streamlit serves the local web app. Plotly remains in the project environment for compatibility.

## 📊 Dataset Documentation

### Source
- **Origin**: UCI Machine Learning Repository — [Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)
- **Citation**: P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance*. In A. Brito and J. Teixeira Eds., Proceedings of 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008) pp. 5–12, Porto, Portugal, April 2008.

### Dataset Statistics
| Metric | Value |
|--------|-------|
| **Total Records** | 649 students |
| **Original Features** | 33 attributes (30 inputs + two excluded grades + G3) |
| **Engineered Features** | 6 additional features (36 total after engineering) |
| **Train/Test Split** | 80/20 (519 train / 130 test) |
| **Target Variable** | G3 (Final Grade, 0–20 scale) |
| **Missing Values** | None |

### Feature Categories

| Category | Features | Count |
|----------|----------|-------|
| **Demographics** | school, sex, age, address, famsize, Pstatus | 6 |
| **Parental Background** | Medu, Fedu, Mjob, Fjob, reason, guardian | 6 |
| **School Context** | traveltime, studytime, failures, schoolsup, famsup, paid, activities, nursery, higher, internet, romantic | 11 |
| **Lifestyle** | famrel, freetime, goout, Dalc, Walc, health, absences | 7 |
| **Previous Grades** | G1, G2 | 2 |

### Data dictionary

The raw file is comma-separated. There are no missing values or exact duplicate rows. G3 ranges from 0 to 19 in this sample, with mean 11.91 and median 12. The grading scale extends to 20.

| Columns | Meaning and encoding |
|---|---|
| school, sex, age | GP or MS school, F or M as recorded, 15 to 22 years |
| address, famsize, Pstatus | Urban U or rural R, up to three LE3 or more GT3, parents together T or apart A |
| Medu, Fedu | Mother and father education from 0 to 4 for none, primary, grades 5 to 9, secondary and higher |
| Mjob, Fjob | Mother and father jobs coded teacher, health, services, at_home or other |
| reason, guardian | School choice coded home, reputation, course or other. Guardian coded mother, father or other |
| traveltime | One-way travel codes 1 through 4 for under 15 minutes, 15 to 30, 30 to 60 or over an hour |
| studytime | Weekly study codes 1 through 4 for under 2 hours, 2 to 5, 5 to 10 or over 10 |
| failures | Previous failure count code, observed from 0 to 3 |
| schoolsup, famsup, paid | Extra school support, family help and paid classes, each yes/no |
| activities, nursery, higher | Extracurricular participation, nursery attendance and intention to study further, each yes/no |
| internet, romantic | Home internet and relationship status, each yes/no |
| famrel, freetime, goout | Family relationship quality, free time and social outings, 1 low to 5 high |
| Dalc, Walc, health | Weekday and weekend alcohol use and self-rated health, 1 low to 5 high |
| absences | School absence count, form accepts 0 to 94 |
| G1, G2, G3 | First period, second period and final grade. Only G3 is the target. All three are excluded from inference |

## System architecture

```text
Raw CSV -> EDA -> seeded train/test split -> engineered tables
                                              |
Training rows -> fold preprocessing + model search -> fitted pipeline -> Joblib
Held-out rows + fitted pipeline -> predictions and evaluation -> results/*.csv
```

### Inference

```text
Streamlit form or notebook widgets (30 values)
  -> src.prediction.predict_performance
  -> src.feature_engineering.engineer_features (36 columns)
  -> reorder to model.feature_names_in_
  -> saved scaler and encoder (19 numeric + 43 indicators)
  -> 300-tree forest -> mean prediction rounded to two decimals
```

## 📁 Directory Structure

```
student-prediction-model/
├── Colab_Demo.ipynb            # Presentation
├── main.ipynb                  # Exploratory scratch notebook
├── uv.lock                     # Resolved project environment
├── app.py                      # Main Streamlit application entry point
├── pyproject.toml              # Project configuration (uv)
├── requirements.txt            # Pip-compatible dependencies
├── test_prediction.py          # Integration tests for feature engineering + prediction
├── README.md                   # This documentation
├── data/
│   ├── raw/
│   │   └── student-por.csv     # Original UCI dataset (649 records, 33 columns)
│   └── processed/
│       └── student_prepared/
│           ├── X_train_engineered.csv   # Train set with 6 engineered features (519×36)
│           ├── X_test_engineered.csv    # Test set with 6 engineered features (130×36)
│           ├── X_train_ready.csv        # Preprocessed train (519×62 after one-hot)
│           ├── X_test_ready.csv         # Preprocessed test (130×62 after one-hot)
│           ├── y_train.csv              # Train targets (519×1)
│           ├── y_test.csv               # Test targets (130×1)
│           └── preprocessor.joblib      # Fitted ColumnTransformer
├── models/
│   └── student_performance_model.joblib  # Trained Pipeline (preprocessor + RF)
├── notebooks/
│   ├── 01_EDA.ipynb            # Exploratory Data Analysis
│   ├── 02_Preprocessing.ipynb  # Feature engineering & preprocessing pipeline
│   └── 03_model_training.ipynb # Model training, CV, tuning, evaluation
├── results/
│   ├── training_results.csv           # Baseline model comparisons (train metrics)
│   ├── cross_validation_results.csv   # 5-fold CV results for 6 models
│   ├── hyperparameter_tuning_results.csv # GridSearchCV before/after comparison
│   ├── feature_importance.csv         # All 62 features with importance scores
│   ├── final_test_results.csv         # Test set: Dummy vs Optimized RF
│   └── test_predictions.csv           # Per-sample predictions with absolute errors
└── src/
    ├── __init__.py
    ├── prediction.py           # predict_performance() - loads model, engineers features, predicts
    └── feature_engineering.py  # engineer_features() - 6 engineered features
```

---

## 🔬 Machine Learning Workflow

Prepared CSV dimensions above exclude the extra row_id used for alignment. The prepared folder also contains scenario.txt and 1.py. Caches and checkpoints are omitted. Colab_Demo_clean.ipynb and fix_notebook.py are unfinished local recovery files. Skip both.

### 1. Exploratory Data Analysis (`notebooks/01_EDA.ipynb`)
- Loaded and inspected raw dataset (649×33)
- Verified no missing values
- Analyzed target distribution (G3: 0–20)
- Explored feature correlations and distributions
- Identified categorical vs numerical features

### 2. Preprocessing & Feature Engineering (`notebooks/02_Preprocessing.ipynb`)
- **Train/Test Split**: 80/20 shuffled without stratification (random_state=42)
- **Feature Engineering** (6 new features):

  | Feature | Formula | Rationale |
  |---------|---------|-----------|
  | `parent_education_mean` | (Medu + Fedu) / 2 | Parental education aggregate |
  | `alcohol_index` | (Dalc + Walc) / 2 | Mean consumption code |
  | `support_count` | schoolsup + famsup + paid (binary sum) | Total academic support |
  | `prior_failure_flag` | 1 if failures > 0 else 0 | Binary failure indicator |
  | `log_absences` | log1p(absences) | Normalize skewed absences |
  | `study_travel_code_gap` | studytime - traveltime | Study vs commute balance |
- **Preprocessing Pipeline**:
  - Numerical (19): StandardScaler
  - Categorical (17): OneHotEncoder(handle_unknown='ignore', sparse_output=False)
  - ColumnTransformer → 62 features after one-hot encoding
- Saved preprocessor and engineered datasets

### 3. Model Training & Evaluation (`notebooks/03_model_training.ipynb`)

#### Baseline Models (Training Set Performance)
| Model | MAE | MSE | RMSE | R² |
|-------|-----|-----|------|-----|
| Dummy Regressor | 2.419 | 10.526 | 3.244 | 0.000 |
| Linear Regression | 1.823 | 6.193 | 2.489 | 0.412 |
| Ridge Regression | 1.823 | 6.193 | 2.489 | 0.412 |
| Decision Tree | 1.644 | 4.887 | 2.211 | 0.536 |
| Random Forest | 1.577 | 4.160 | 2.040 | 0.605 |
| Gradient Boosting | 1.242 | 2.599 | 1.612 | 0.753 |

#### 5-Fold Cross-Validation (Engineered Features)
| Model | Train RMSE | CV MAE | CV MSE | CV RMSE | CV R² | RMSE Std |
|-------|------------|--------|--------|---------|-------|----------|
| Random Forest | 1.976 | 2.015 | 7.350 | 2.694 | 0.285 | 0.305 |
| Ridge Regression | 2.457 | 2.026 | 7.595 | 2.739 | 0.251 | 0.305 |
| Linear Regression | 2.457 | 2.029 | 7.609 | 2.742 | 0.250 | 0.305 |
| Gradient Boosting | 1.519 | 2.112 | 8.063 | 2.825 | 0.209 | 0.285 |
| Decision Tree | 2.129 | 2.252 | 10.109 | 3.171 | 0.002 | 0.231 |
| Dummy Regressor | 3.241 | 2.428 | 10.603 | 3.233 | -0.020 | 0.391 |

#### Hyperparameter Tuning (GridSearchCV)

**Random Forest** — 108 combinations (5-fold CV)
- **Best Params**: `n_estimators=300, max_depth=7, min_samples_split=10, min_samples_leaf=4`
- **Best CV RMSE**: 2.656 (1.41% improvement)

**Ridge Regression** — 9 alphas
- **Best Params**: `alpha=50`
- **Best CV RMSE**: 2.711 (1.02% improvement)

**Gradient Boosting** — 81 combinations
- **Best Params**: `n_estimators=50, learning_rate=0.1, max_depth=2, min_samples_leaf=10`
- **Best CV RMSE**: 2.662 (5.78% improvement)

**Selected Model**: **Optimized Random Forest** (best CV RMSE: 2.656)

### 4. Final Test Set Evaluation

| Model | MAE | MSE | RMSE | R² |
|-------|-----|-----|------|-----|
| Dummy Regressor | 2.395 | 10.065 | 3.173 | -0.032 |
| Optimized Random Forest | 2.033 | 7.693 | 2.774 | 0.211 |

#### Prediction Accuracy Tolerances
| Tolerance | Percentage |
|-----------|------------|
| Within ±1 mark | 36.92% |
| Within ±2 marks | 57.69% |
| Within ±3 marks | 77.69% |
| Within ±4 marks | 86.92% |

### 5. Feature Importance (Top 15)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | failures | 0.170 |
| 2 | prior_failure_flag | 0.152 |
| 3 | study_travel_code_gap | 0.051 |
| 4 | alcohol_index | 0.045 |
| 5 | absences | 0.035 |
| 6 | parent_education_mean | 0.033 |
| 7 | log_absences | 0.032 |
| 8 | Dalc | 0.029 |
| 9 | school_MS | 0.028 |
| 10 | Fedu | 0.028 |
| 11 | freetime | 0.028 |
| 12 | school_GP | 0.027 |
| 13 | health | 0.025 |
| 14 | reason_other | 0.020 |
| 15 | higher_yes | 0.020 |

**Key Insight**: Past failures (`failures`, `prior_failure_flag`) are the strongest predictors, followed by engineered features capturing study/commute balance and alcohol consumption.

---

## 📈 Experimental Results

All results are saved in `results/` directory as CSV files:

| File | Description |
|------|-------------|
| `training_results.csv` | Baseline model performance on training set |
| `cross_validation_results.csv` | 5-fold CV metrics for 6 models |
| `hyperparameter_tuning_results.csv` | Before/after GridSearchCV comparison |
| `feature_importance.csv` | All 62 features with importance scores |
| `final_test_results.csv` | Test set: Dummy vs Optimized Random Forest |
| `test_predictions.csv` | Per-sample actual/predicted/error analysis |

### Model Artifacts
- `models/student_performance_model.joblib` — Full Pipeline (preprocessor + RF)
- `data/processed/student_prepared/preprocessor.joblib` — Fitted ColumnTransformer

---


The forest uses random_state=42. Training scores describe fit on seen examples. Compare validation RMSE for selection, then report the held-out scores once. Test MAE is 2.0330 marks, MSE is 7.6933 squared marks, RMSE is 2.7737 marks and R squared is 0.2111. The mean baseline has RMSE 3.1726. Tolerances use unrounded absolute errors.

## Local setup

Use a trusted checkout. Joblib files and Python modules can execute code. If starting from Git, use the configured origin and copy the demo notebook into the root if it has yet to be published.

```bash
git clone https://github.com/keshav991/student-performance-prediction.git student-prediction-model
cd student-prediction-model
```

With [uv](https://github.com/astral-sh/uv) installed, run from the root in a fresh checkout. For an existing working environment skip synchronization and use the last three commands as needed. Stop each server with Ctrl+C before using the same terminal again.

```bash
uv sync --frozen --python 3.12
uv run --no-sync python -B test_prediction.py
uv run --no-sync streamlit run app.py
uv run --no-sync jupyter lab Colab_Demo.ipynb
```

Alternatively use Python 3.12 with pip in a new virtual environment. Run `python -m venv .venv`, then `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in bash.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -B test_prediction.py
python -m streamlit run app.py
python -m jupyter lab Colab_Demo.ipynb
```

Open [local Streamlit](http://localhost:8501), choose **Predict Student Performance** in the sidebar, review the student profile, select **Predict Final Grade** and compare the estimate with the evaluation and importance views. The integration test independently reconstructs the six columns for all test rows and checks the first prediction against the pipeline.

```text
Feature engineering verified successfully!
Prediction verified successfully!
Predicted Grade: 12.23 / 20
```

## Google Colab

1. Prepare the current notebook and a ZIP containing the files below. Keep the directory structure. Exclude .git, .venv, caches and secrets. For the current tracked resources you can run `git archive --format=zip --output=demo.zip HEAD data/raw/student-por.csv data/processed/student_prepared/X_test_engineered.csv data/processed/student_prepared/X_test_ready.csv data/processed/student_prepared/y_test.csv models results src test_prediction.py app.py`. This uses committed resources. Upload the notebook separately.
2. Open [Google Colab](https://colab.research.google.com/), choose **File > Upload notebook** and select Colab_Demo.ipynb. Connect a CPU runtime with Python 3.12 and internet access for packages.
3. Run section 2 first. It checks exact versions and installs the demo subset only if necessary. After an installation restart the session and run from the top. Avoid resetting the runtime during the presentation.
4. In section 3 choose one source below. Run the remaining cells in order. Sections 4 to 8 cover exploration, preprocessing, selection and evaluation. Try **Predict final grade** in section 9. Defaults give 11.99/20. Section 10 is optional reading. Section 11 independently checks 12.23/20. Finish with the limitations in section 12.
5. Rehearse once in the chosen runtime. Keep local Jupyter available if package downloads or hosted widgets fail.

| Source | Action |
|---|---|
| `zip` | Default in Colab. Select one trusted ZIP when prompted. Upload again after runtime deletion |
| `github` | Replace the source assignment with `source = 'github'` to clone the configured origin. Requires public access and complete artifacts on the default branch |
| `drive` | Set `source = 'drive'`, extract the project under My Drive, edit drive_folder and approve the mount only in a trusted session |
| `local` | Default in local Jupyter. Open from the root or set folder to the extracted project |

### Required resources

- [Raw data](data/raw/student-por.csv) and X_test_engineered.csv, X_test_ready.csv and y_test.csv in [student_prepared](data/processed/student_prepared)
- [Saved pipeline](models/student_performance_model.joblib), [source package](src), [integration test](test_prediction.py) and all six CSVs in [results](results)
- [app.py](app.py) for optional Streamlit only. Colab needs an authenticated proxy with WebSocket support to reach the remote port. Section 10 explains manual startup and shutdown. A public tunnel could reveal inputs or results. The primary demo opens no server and requires no credentials.

### Reproducibility and troubleshooting

- Use the same commit for all resources. The notebook checks row order, transformations, predictions, importances and both test score rows against saved files. The standalone preprocessor.joblib was saved under scikit-learn 1.8.0. Leave it unloaded. The final pipeline includes its own fitted transformer and runs with 1.10.0, NumPy 2.5.5, SciPy 1.18.1 and Joblib 1.6.0.
- To review development, read [EDA](notebooks/01_EDA.ipynb), [preprocessing](notebooks/02_Preprocessing.ipynb), then [training](notebooks/03_model_training.ipynb). These are historical notebooks. The first two expect student-por.csv in the working directory and preprocessing writes student_prepared there. Training expects a working directory of notebooks/ and prepared data under ../data/processed/student_prepared/. Use a disposable copy for experiments since rerunning training can overwrite artifacts. No development notebook is needed for the demo.
- Missing file or mismatched feature names? Check the ZIP layout, remove any extra project copies from the upload and restart after changing sources. Never add row_id or grades to the form.
- Missing modules or binary incompatibility? Check the selected kernel and Python version. Use a fresh environment with the pinned versions. If Colab cannot resolve the pins, use local Jupyter. Avoid substituting another scikit-learn version.
- Blank controls? Reconnect the kernel, check ipywidgets and rerun setup through the form. If port 8501 is busy, use `python -m streamlit run app.py --server.port 8502`.

## Limitations and future work

Only two schools are represented. Self-reported habits may be noisy and total absences may be unavailable early in the year. The two failure indicators overlap, so their forest importances cannot establish independent effects. The modest test score and large individual errors make this unsuitable for grading, admissions or allocation of support. Future work could compare additional cohorts, evaluate subgroup errors, restrict features to a defined prediction date and calibrate prediction intervals.

## Dataset attribution and educational use

This project uses the [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance) which is publicly available for research purposes. The code is provided for educational and demonstration purposes.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📞 Contact

For questions or issues, please open a GitHub issue.
#   s t u d e n t - p e r f o r m a n c e - p r e d i c t i o n - s y s t e m  
 
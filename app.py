"""
Student Performance Prediction - Streamlit Dashboard

A professional dashboard for predicting student final grades (G3) based on
student attributes. Uses an optimised Random Forest Regressor model.

Author: Claude Code
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Import existing prediction modules
from src.feature_engineering import engineer_features
from src.prediction import predict_performance, model, BASE_DIR


# =============================================================================
# Page Configuration
# =============================================================================
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =============================================================================
# Constants and Data Loading
# =============================================================================

# Categorical feature definitions with human-readable labels
CATEGORICAL_OPTIONS = {
    'school': {'GP': 'Gabriel Pereira (GP)', 'MS': 'Mok Deixan (MS)'},
    'sex': {'F': 'Female (F)', 'M': 'Male (M)'},
    'address': {'U': 'Urban (U)', 'R': 'Rural (R)'},
    'famsize': {'LE3': 'Less than or equal to 3', 'GT3': 'Greater than 3'},
    'Pstatus': {'T': 'Living together (T)', 'A': 'Apart from student (A)'},
    'Mjob': {'at_home': 'At home', 'health': 'Health service', 'other': 'Other', 'services': 'Services', 'teacher': 'Teacher'},
    'Fjob': {'at_home': 'At home', 'health': 'Health service', 'other': 'Other', 'services': 'Services', 'teacher': 'Teacher'},
    'reason': {'course': 'Course choice', 'home': 'Home reasons', 'other': 'Other', 'reputation': 'School reputation'},
    'guardian': {'father': 'Father', 'mother': 'Mother', 'other': 'Other'},
    'schoolsup': {'yes': 'Yes', 'no': 'No'},
    'famsup': {'yes': 'Yes', 'no': 'No'},
    'paid': {'yes': 'Yes', 'no': 'No'},
    'activities': {'yes': 'Yes', 'no': 'No'},
    'nursery': {'yes': 'Yes', 'no': 'No'},
    'higher': {'yes': 'Yes', 'no': 'No'},
    'internet': {'yes': 'Yes', 'no': 'No'},
    'romantic': {'yes': 'Yes', 'no': 'No'}
}

# Numerical feature ranges (min, max, default)
NUMERICAL_RANGES = {
    'age': (15, 22, 18),
    'traveltime': (1, 4, 2),
    'studytime': (1, 4, 2),
    'failures': (0, 4, 0),
    'famrel': (1, 5, 3),
    'freetime': (1, 5, 3),
    'goout': (1, 5, 3),
    'Dalc': (1, 5, 3),
    'Walc': (1, 5, 3),
    'health': (1, 5, 5),
    'absences': (0, 94, 4),
    'Medu': (0, 4, 2),
    'Fedu': (0, 4, 2),
}


# =============================================================================
# Sidebar Navigation
# =============================================================================
st.sidebar.title("📚 Student Performance Prediction")
st.sidebar.markdown("---")

PAGE = st.sidebar.radio(
    "Navigation",
    ["📊 Overview", "🔮 Predict Student Performance", "📈 Model Performance", "🎯 Feature Importance", "ℹ️ About Project"]
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "⚠️ This is an educational prototype.\n"
    "Predictions are estimates only and should not be used for consequential decisions."
)


# =============================================================================
# Page 1: Overview
# =============================================================================
if PAGE == "📊 Overview":
    st.title("Student Performance Prediction System")
    st.markdown("---")

    st.markdown("""
    ### Project Objective

    This project develops a machine learning model to predict student academic performance
    (final grade, G3) based on student attributes. The model assists in early identification
    of at-risk students for targeted support interventions.

    ---

    ### Dataset Summary

    The model is trained on the **Student Performance Dataset** from the UCI Machine Learning Repository.
    This dataset includes two Portuguese schools and contains academic performance metrics along with
    demographic, social, and family-related attributes.

    | Metric | Value |
    |--------|-------|
    | **Total Student Records** | 649 |
    | **Training Samples** | 519 |
    | **Testing Samples** | 130 |
    | **Input Features** | 30 original attributes |
    | **Engineered Features** | 6 derived features |
    | **Final Feature Count** | 36 |

    ---

    ### Machine Learning Model

    **Selected Model: Optimised Random Forest Regressor**

    | Hyperparameter | Value |
    |----------------|-------|
    | n_estimators | 300 |
    | max_depth | 7 |
    | min_samples_split | 10 |
    | min_samples_leaf | 4 |
    | random_state | 42 |

    ---

    ### Key Evaluation Metrics

    | Metric | Value |
    |--------|-------|
    | **MAE** (Mean Absolute Error) | 2.03 marks |
    | **MSE** (Mean Squared Error) | 7.69 |
    | **RMSE** (Root Mean Squared Error) | 2.77 marks |
    | **R²** (Coefficient of Determination) | 0.21 |

    **Prediction Accuracy:**
    - Within ±1 mark: **36.9%**
    - Within ±2 marks: **57.7%**
    - Within ±3 marks: **77.7%**
    - Within ±4 marks: **86.9%**

    ---

    ### Prediction Workflow

    1. **Input Collection**: Gather student attributes through the prediction form
    2. **Feature Engineering**: Compute 6 derived features from raw inputs
    3. **Preprocessing**: Apply fitted scaling and encoding transformations
    4. **Prediction**: Run through the trained Random Forest model
    5. **Result**: Estimate final grade (G3) on a 0-20 scale

    ---

    ### Navigation

    Use the sidebar to navigate between pages:
    - **Predict Student Performance**: Enter student attributes and get a grade estimate
    - **Model Performance**: View detailed evaluation metrics and visualizations
    - **Feature Importance**: See which features drive predictions
    - **About Project**: Learn about methodology and limitations
    """)


# =============================================================================
# Page 2: Predict Student Performance
# =============================================================================
elif PAGE == "🔮 Predict Student Performance":
    st.title("🔮 Predict Student Performance")
    st.markdown("---")

    st.markdown("""
    Enter student attributes below to predict their final grade (G3).
    The model will automatically compute derived features and provide an estimate.
    """)

    # Create form
    with st.form("prediction_form", clear_on_submit=False):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📋 Personal Information")
            school = st.selectbox("School", options=['GP', 'MS'], format_func=lambda x: CATEGORICAL_OPTIONS['school'][x], help="Which school the student attends")
            age = st.number_input("Age", min_value=15, max_value=22, value=18, help="Student's age in years")
            sex = st.selectbox("Gender", options=['F', 'M'], format_func=lambda x: CATEGORICAL_OPTIONS['sex'][x], help="Student's gender")

        with col2:
            st.subheader("🏠 Family Background")
            address = st.selectbox("Address", options=['U', 'R'], format_func=lambda x: CATEGORICAL_OPTIONS['address'][x], help="Urban or Rural residence")
            famsize = st.selectbox("Family Size", options=['LE3', 'GT3'], format_func=lambda x: CATEGORICAL_OPTIONS['famsize'][x], help="Family size category")
            Pstatus = st.selectbox("Parent Status", options=['T', 'A'], format_func=lambda x: CATEGORICAL_OPTIONS['Pstatus'][x], help="Living with parents: T=Together, A=Apart")
            Medu = st.slider("Mother's Education", min_value=0, max_value=4, value=2, help="0=None, 1=Secondary, 2=4th/5th, 3=3rd, 4=Secondary")
            Fedu = st.slider("Father's Education", min_value=0, max_value=4, value=2, help="0=None, 1=Secondary, 2=4th/5th, 3=3rd, 4=Secondary")
            Mjob = st.selectbox("Mother's Job", options=['at_home', 'health', 'services', 'teacher', 'other'],
                               format_func=lambda x: CATEGORICAL_OPTIONS['Mjob'][x])
            Fjob = st.selectbox("Father's Job", options=['at_home', 'health', 'services', 'teacher', 'other'],
                               format_func=lambda x: CATEGORICAL_OPTIONS['Fjob'][x])
            guardian = st.selectbox("Guardian", options=['father', 'mother', 'other'], format_func=lambda x: CATEGORICAL_OPTIONS['guardian'][x])

        st.markdown("---")

        with col1:
            st.subheader("🏫 Academic Background")
            reason = st.selectbox("Reason for Choosing School", options=['course', 'home', 'other', 'reputation'],
                                format_func=lambda x: CATEGORICAL_OPTIONS['reason'][x], help="Reason for choosing this school")
            traveltime = st.slider("Travel Time", min_value=1, max_value=4, value=2,
                                  help="1=<15 min, 2=15-30 min, 3=30-60 min, 4=>60 min")
            studytime = st.slider("Study Time", min_value=1, max_value=4, value=2,
                                 help="1=<2 hours, 2=2-5 hours, 3=5-10 hours, 4=>10 hours")
            failures = st.number_input("Past Class Failures", min_value=0, max_value=4, value=0,
                                       help="Number of past class failures")

        with col2:
            st.subheader("🎓 Educational Support")
            schoolsup = st.radio("School Support", options=['no', 'yes'], help="Extra school support")
            famsup = st.radio("Family Support", options=['no', 'yes'], help="Family educational support")
            paid = st.radio("Paid Classes", options=['no', 'yes'], help="Extra paid classes")
            activities = st.radio("Extracurricular Activities", options=['no', 'yes'], help="Participation in activities")
            nursery = st.radio("Nursery School", options=['no', 'yes'], help="Attended nursery school")
            higher = st.radio("Higher Education Desire", options=['no', 'yes'], help="Wants higher education")
            internet = st.radio("Internet Access", options=['no', 'yes'], help="Internet at home")
            romantic = st.radio("Romantic Relationship", options=['no', 'yes'], help="In romantic relationship")

        st.markdown("---")

        with col1:
            st.subheader("📚 Study Habits")
            famrel = st.slider("Family Relationship", min_value=1, max_value=5, value=3,
                              help="1=Very Bad, 5=Excellent")
            freetime = st.slider("Free Time After School", min_value=1, max_value=5, value=3,
                                help="1=Very Low, 5=Very High")
            goout = st.slider("Going Out Frequency", min_value=1, max_value=5, value=3,
                             help="1=Very Low, 5=Very High")

        with col2:
            st.subheader("⚠️ Attendance & Lifestyle")
            Dalc = st.slider("Weekday Alcohol Consumption", min_value=1, max_value=5, value=3,
                            help="1=Very Low, 5=Very High")
            Walc = st.slider("Weekend Alcohol Consumption", min_value=1, max_value=5, value=3,
                            help="1=Very Low, 5=Very High")
            health = st.slider("Self-Reported Health", min_value=1, max_value=5, value=5,
                              help="1=Very Bad, 5=Very Good")
            absences = st.number_input("School Absences", min_value=0, max_value=94, value=4,
                                       help="Number of school absences")

        st.markdown("---")
        st.markdown("⚙️ **Auto-computed Engineered Features:**")
        st.markdown("- **Parent Education Mean**: Average of mother and father's education")
        st.markdown("- **Alcohol Index**: Average of weekday and weekend alcohol consumption")
        st.markdown("- **Support Count**: Number of support types (schoolsup, famsup, paid)")
        st.markdown("- **Prior Failure Flag**: Whether student had any prior failures")
        st.markdown("- **Log Absences**: Natural log of (absences + 1)")
        st.markdown("- **Study-Travel Gap**: Difference between study time and travel time")

        submitted = st.form_submit_button("🎯 Predict Final Grade", type="primary")

    if submitted:
        try:
            # Build student data dictionary
            student_data = {
                'school': school,
                'sex': sex,
                'age': int(age),
                'address': address,
                'famsize': famsize,
                'Pstatus': Pstatus,
                'Medu': int(Medu),
                'Fedu': int(Fedu),
                'Mjob': Mjob,
                'Fjob': Fjob,
                'reason': reason,
                'guardian': guardian,
                'traveltime': int(traveltime),
                'studytime': int(studytime),
                'failures': int(failures),
                'schoolsup': schoolsup,
                'famsup': famsup,
                'paid': paid,
                'activities': activities,
                'nursery': nursery,
                'higher': higher,
                'internet': internet,
                'romantic': romantic,
                'famrel': int(famrel),
                'freetime': int(freetime),
                'goout': int(goout),
                'Dalc': int(Dalc),
                'Walc': int(Walc),
                'health': int(health),
                'absences': int(absences),
            }

            # Get prediction
            prediction = predict_performance(student_data)

            # Calculate percentage equivalent
            percentage = round((prediction / 20) * 100, 1)

            # Display result with success message
            st.success(f"✅ Prediction completed!")

            col_result1, col_result2 = st.columns(2)
            with col_result1:
                st.metric("Predicted Final Grade (G3)", f"{prediction} / 20")
            with col_result2:
                st.metric("Equivalent Percentage", f"{percentage}%")

            st.info("📌 **Note**: This prediction is an estimate based on historical patterns. "
                   "Actual grades depend on many factors not captured in the model.")

        except Exception as e:
            st.error(f"❌ Error during prediction: {str(e)}")


# =============================================================================
# Page 3: Model Performance
# =============================================================================
elif PAGE == "📈 Model Performance":
    st.title("📈 Model Performance")
    st.markdown("---")

    # Load results data
    results_path = BASE_DIR / "results"

    try:
        training_results = pd.read_csv(results_path / "training_results.csv", index_col=0)
        final_test = pd.read_csv(results_path / "final_test_results.csv", index_col=0)
        cv_results = pd.read_csv(results_path / "cross_validation_results.csv")
        tuning_results = pd.read_csv(results_path / "hyperparameter_tuning_results.csv", index_col=0)
        test_predictions = pd.read_csv(results_path / "test_predictions.csv")
    except FileNotFoundError as e:
        st.error(f"❌ Results file not found: {e}")
        st.stop()

    # Model comparison table
    st.subheader("📊 Model Comparison (Training)")
    st.dataframe(
        training_results.style.format({
            'MAE': '{:.4f}',
            'MSE': '{:.4f}',
            'RMSE': '{:.4f}',
            'R2': '{:.4f}'
        })
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎯 Final Test Results")
        model_name = list(final_test.index)[-1]
        test_data = final_test.loc[model_name]
        st.metric("MAE", f"{test_data['MAE']:.4f}")
        st.metric("MSE", f"{test_data['MSE']:.4f}")
        st.metric("RMSE", f"{test_data['RMSE']:.4f}")
        st.metric("R²", f"{test_data['R2']:.4f}")

    with col2:
        st.subheader("⚙️ Hyperparameter Tuning")
        st.table(tuning_results.style.format({
            'Before Tuning RMSE': '{:.4f}',
            'After Tuning RMSE': '{:.4f}',
            'Improvement (%)': '{:.2f}%'
        }))

    st.markdown("---")

    st.subheader("📈 Cross-Validation Results")
    st.dataframe(
        cv_results.style.format({
            'Train RMSE': '{:.4f}',
            'CV MAE': '{:.4f}',
            'CV MSE': '{:.4f}',
            'CV RMSE': '{:.4f}',
            'CV R2': '{:.4f}',
            'RMSE Std': '{:.4f}'
        })
    )

    st.markdown("---")

    st.subheader("🎯 Prediction Error Tolerance")
    tolerance_data = {
        'Tolerance': ['±1 mark', '±2 marks', '±3 marks', '±4 marks'],
        'Percentage': [36.92, 57.69, 77.69, 86.92]
    }
    tolerance_df = pd.DataFrame(tolerance_data)
    st.bar_chart(tolerance_df.set_index('Tolerance'))

    st.markdown("---")

    st.subheader("📉 Actual vs Predicted Grades")
    st.line_chart(test_predictions[['Actual Grade', 'Predicted Grade']].iloc[:30])

    st.markdown("---")

    st.subheader("🔶 Residual Distribution (First 30 Predictions)")
    residuals = test_predictions['Absolute Error']
    st.progress(int(residuals.mean() / 20 * 100))
    st.caption(f"Mean Absolute Error: {residuals.mean():.4f} marks")


# =============================================================================
# Page 4: Feature Importance
# =============================================================================
elif PAGE == "🎯 Feature Importance":
    st.title("🎯 Feature Importance")
    st.markdown("---")

    # Load feature importance data
    importance_path = BASE_DIR / "results" / "feature_importance.csv"

    try:
        feature_importance = pd.read_csv(importance_path)
    except FileNotFoundError:
        st.error("❌ Feature importance file not found")
        st.stop()

    # Get top 15 features
    top_features = feature_importance.head(15).copy()

    # Clean up feature names for display
    def clean_feature_name(name):
        """Convert feature name to human-readable format"""
        # Remove prefix (num__ or cat__)
        name = name.replace('num__', '').replace('cat__', '')
        # Replace underscores with spaces
        name = name.replace('_', ' ').title()
        return name

    top_features['Display Name'] = top_features['Feature'].apply(clean_feature_name)

    # Display top features
    st.subheader("🏆 Top 15 Most Important Features")
    st.dataframe(
        top_features[['Display Name', 'Importance']].reset_index(drop=True).style.format({
            'Importance': '{:.4f}'
        })
    )

    st.markdown("---")

    # Create horizontal bar chart
    fig_data = top_features[::-1][['Display Name', 'Importance']]
    st.bar_chart(fig_data.set_index('Display Name'))

    st.markdown("---")

    st.subheader("🔬 Engineered Features")
    st.info("""
    **The 6 Engineered Features** are derived from raw inputs to capture important patterns:

    | Feature | Formula | Purpose |
    |---------|---------|---------|
    | **Parent Education Mean** | (Medu + Fedu) / 2 | Combined parental education impact |
    | **Alcohol Index** | (Dalc + Walc) / 2 | Average alcohol consumption across week |
    | **Support Count** | sum(schoolsup, famsup, paid == 'yes') | Number of support programs |
    | **Prior Failure Flag** | (failures > 0).astype(int) | Binary indicator of past academic struggles |
    | **Log Absences** | log1p(absences) | Transformed absences (handles skew) |
    | **Study-Travel Gap** | studytime - traveltime | Net available study time |
    """)

    st.markdown("---")

    st.subheader("📗 About Random Forest Feature Importance")
    st.info("""
    Random Forest feature importance is computed as the average of permutation importances
    across all trees in the forest. It measures how much each feature contributes to
    reducing impurity across all splits in the model.

    **Important Notes:**
    - Feature importance represents **predictive power**, not **causal relationships**
    - Related features may share predictive information
    - High importance for some features (like 'failures') reflects their strong predictive signal
    - Engineered features like 'prior_failure_flag' capture non-linear relationships
    """)


# =============================================================================
# Page 5: About Project
# =============================================================================
elif PAGE == "ℹ️ About Project":
    st.title("ℹ️ About Project")
    st.markdown("---")

    st.markdown("""
    ### 🎯 Project Objective

    This project develops a machine learning model to **predict student final grades (G3)**
    based on student attributes. The model assists educators in early identification of
    at-risk students for targeted support interventions.

    ---

    ### 📊 Dataset Description

    The model is trained on the **Student Performance Dataset** from the UCI Machine Learning
    Repository, collected by Portuguese schools. The dataset contains 649 student records with
    33 attributes each (including G1, G2, G3 grades).

    **Data Sources:** Two Portuguese schools (Gabriel Pereira and Mok Deixan)
    **Total Records:** 649 students
    - Training set: 519 students
    - Testing set: 130 students

    ### 🧪 Machine Learning Methodology

    1. **Exploratory Data Analysis** - Identified patterns and correlations
    2. **Data Preprocessing** - Handled missing values, encoded categoricals, scaled numerics
    3. **Feature Engineering** - Created 6 derived features from raw inputs
    4. **Model Training** - Trained 6 regression models
    5. **Cross-Validation** - Five-fold CV for robust evaluation
    6. **Hyperparameter Tuning** - Grid search optimization
    7. **Model Selection** - Selected based on test performance

    ### 🔧 Data Preprocessing Workflow

    - **Categorical Features**: One-hot encoded using sklearn's OneHotEncoder
    - **Numerical Features**: Standardised using StandardScaler
    - **Pipeline**: Preprocessing and model bundled in a single joblib file

    ### 🎨 Feature Engineering

    Six engineered features capture educational patterns:
    - Parent education interaction effects
    - Alcohol consumption trends
    - Support system utilization
    - Academic history indicators
    - Non-linear attendance patterns
    - Study time optimisation

    ### ⚙️ Model Selection Process

    Six regression models were compared:
    1. Dummy Regressor (baseline)
    2. Linear Regression
    3. Ridge Regression
    4. Decision Tree
    5. Random Forest (selected)
    6. Gradient Boosting

    **Selected Model: Optimised Random Forest**
    - Best balance of bias-variance tradeoff
    - Robust to outliers
    - Provides feature importance

    ### 💻 Technology Stack

    - **Python 3.x**
    - **pandas** - Data manipulation
    - **numpy** - Numerical computing
    - **scikit-learn** - ML algorithms and preprocessing
    - **joblib** - Model serialization
    - **Streamlit** - Web application
    - **Plotly** - Interactive visualizations

    ### 🏗️ System Architecture

    ```
    ┌─────────────────────────────────────────────────────────┐
    │                    Streamlit App                         │
    │  (User Interface & Navigation)                          │
    └──────────────────────┬──────────────────────────────────┘
                           │
                           ▼
    ┌─────────────────────────────────────────────────────────┐
    │              Feature Engineering Module                    │
    │  (Computes 6 derived features)                            │
    └──────────────────────┬──────────────────────────────────┘
                           │
                           ▼
    ┌─────────────────────────────────────────────────────────┐
    │              Saved Model (joblib)                        │
    │  Pipeline: [ColumnTransformer → RandomForest]           │
    │  - OneHotEncoder, StandardScaler                        │
    │  - Random Forest (300 trees, depth=7)                   │
    └──────────────────────┬──────────────────────────────────┘
                           │
                           ▼
    ┌─────────────────────────────────────────────────────────┐
    │              Prediction Result                           │
    │  Estimated final grade (G3) on 0-20 scale               │
    └─────────────────────────────────────────────────────────┘
    ```

    ---

    ### ⚠️ Model Limitations

    - **Modest Predictive Power**: R² of 0.21 means the model explains only ~21% of variation
    - **Average Error**: MAE of ~2.03 marks (one letter grade)
    - **Not Causally Interpretable**: Feature importance ≠ causation
    - **Context Missing**: Doesn't capture teacher quality, curriculum difficulty, etc.
    - **Demographic Focus**: Model trained on Portuguese students, may not generalise

    ### 🔮 Potential Future Improvements

    1. **Enhanced Data Collection** - Include teacher evaluations, curriculum metrics
    2. **Advanced Models** - Experiment with XGBoost, Neural Networks
    3. **Feature Engineering** - Interaction terms, polynomial features
    4. **Ensemble Methods** - Combine multiple model predictions
    5. **Temporal Analysis** - Track grades over time
    6. **Intervention Tracking** - Measure effectiveness of support programs

    ---

    ### ⚖️ Important Disclaimer

    **This application is an educational prototype only.**

    The model predictions are statistical estimates, not guarantees of future performance.
    They should **not** be used for:
    - Academic decisions (grade assignment, grading)
    - Student admission or selection
    - Resource allocation
    - Any consequential decision affecting students

    Always combine model predictions with human judgment and additional contextual information.
    """)


# =============================================================================
# Footer
# =============================================================================
st.sidebar.markdown("---")
st.sidebar.caption(
    "Student Performance Prediction System\n"
    "v1.0 | Educational Prototype\n"
    "⚠️ Not for production decision-making"
)
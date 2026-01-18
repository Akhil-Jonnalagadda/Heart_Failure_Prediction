# Heart Failure Prediction using Machine Learning 🫀

A comprehensive end-to-end machine learning project that predicts mortality risk in heart failure patients using clinical data. This project demonstrates the complete data science workflow from data exploration to model deployment and visualization.

---

## 📊 About the Dataset

Cardiovascular diseases (CVDs) are the **leading cause of death globally**, claiming approximately **17.9 million lives annually** — representing 31% of all deaths worldwide. Heart failure is a critical medical condition that often results from CVDs and requires early detection and intervention.

### Dataset Overview
- **Total Patients**: 299
- **Features**: 12 clinical variables + 1 target variable
- **Target Variable**: `DEATH_EVENT` (binary classification)
- **Source**: [Kaggle – Heart Failure Clinical Dataset](https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data)

### Clinical Features

| Feature | Description | Type |
|---------|-------------|------|
| **age** | Age of the patient | Continuous (years) |
| **anaemia** | Decrease of red blood cells or hemoglobin | Binary (0 = No, 1 = Yes) |
| **creatinine_phosphokinase** | Level of CPK enzyme in blood | Continuous (mcg/L) |
| **diabetes** | If patient has diabetes | Binary (0 = No, 1 = Yes) |
| **ejection_fraction** | Percentage of blood leaving heart each contraction | Continuous (%) |
| **high_blood_pressure** | If patient has hypertension | Binary (0 = No, 1 = Yes) |
| **platelets** | Platelet count in blood | Continuous (kiloplatelets/mL) |
| **serum_creatinine** | Level of creatinine in blood | Continuous (mg/dL) |
| **serum_sodium** | Level of sodium in blood | Continuous (mEq/L) |
| **sex** | Gender | Binary (0 = Female, 1 = Male) |
| **smoking** | If patient smokes | Binary (0 = No, 1 = Yes) |
| **time** | Follow-up period | Continuous (days) |
| **DEATH_EVENT** | If patient died during follow-up | Binary (0 = Survived, 1 = Died) |

---

## 🎯 Project Objectives

1. **Data Exploration**: Understand patterns, distributions, and correlations in clinical data
2. **Data Preprocessing**: Clean, standardize, and prepare data for modeling
3. **Model Development**: Train and compare multiple machine learning algorithms
4. **Model Evaluation**: Assess performance using accuracy, precision, recall, F1-score, and R² metrics
5. **Risk Prediction**: Generate mortality risk scores for each patient
6. **Visualization**: Create interactive Tableau dashboard for clinical insights
7. **Model Deployment**: Save best-performing model for future predictions

---

## 🧠 Machine Learning Pipeline

### 1. Exploratory Data Analysis (EDA)
- Statistical summary of all features
- Missing value analysis (none found)
- Target variable distribution analysis
- Feature correlation analysis
- Visualization of key clinical indicators

### 2. Data Preprocessing
- **Feature Scaling**: StandardScaler applied to continuous variables
  - age, creatinine_phosphokinase, ejection_fraction
  - platelets, serum_creatinine, serum_sodium, time
- **Train-Test Split**: 75% training, 25% testing (stratified)
- **Binary Features**: Kept as-is (already 0/1 encoded)

### 3. Models Trained & Evaluated
The following algorithms were implemented with hyperparameter tuning:

| Model | Description | Key Parameters Tuned |
|-------|-------------|---------------------|
| **Logistic Regression** | Linear model for binary classification | C, penalty (L1/L2), solver |
| **Random Forest** | Ensemble of decision trees | n_estimators, max_depth, min_samples_split |
| **XGBoost** | Gradient boosting algorithm | learning_rate, max_depth, n_estimators |
| **Neural Network (MLP)** | Multi-layer perceptron | hidden_layer_sizes, activation, alpha |

### 4. Model Selection
- **Best Model**: Logistic Regression with L1 regularization
- **Hyperparameters**: C=0.1, penalty='l1', solver='liblinear'
- **Evaluation Metrics**: 
  - R² Score
  - Classification Report (Precision, Recall, F1-Score)
  - Test Accuracy

### 5. Predictions & Risk Scoring
- Binary predictions (0 = Survive, 1 = Death)
- Continuous risk scores (probability of death event)
- Exported to CSV for Tableau visualization

---

## 🛠️ Technology Stack

### Languages & Libraries
- **Python 3.x**
  - `pandas` - Data manipulation and analysis
  - `numpy` - Numerical computing
  - `scikit-learn` - Machine learning algorithms and preprocessing
  - `xgboost` - Gradient boosting
  - `matplotlib` & `seaborn` - Data visualization
  - `joblib` - Model serialization

### Tools & Platforms
- **Jupyter Notebook** - Interactive development environment
- **Tableau Desktop** - Business intelligence and visualization
- **Conda/Anaconda** - Environment and package management
- **Git/GitHub** - Version control
- **VS Code** - Code editor

---

## 📁 Project Structure

```
heart-failure-prediction-ml/
│
├── README.md                           # Project documentation
│
├── dataset/                            # Dataset directory
│   └── heart_failure_clinical_records_dataset.csv
│
├── analysis_notebook/                  # Jupyter notebooks for analysis
│   ├── EDA_and_Modeling.ipynb          # Main analysis and modeling notebook
│   ├── heart_failure_predictions_tableau.csv  # Predictions for Tableau
│   └── models/                         # Notebook-specific models
│
├── model/                              # Trained ML models
│   └── best_model_logistic_regression.pkl
│
└── tableau_data/                       # Tableau workbook
  └── HFRPD.twbx                      # Heart Failure Risk Prediction Dashboard
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- Conda or pip package manager
- Tableau Desktop (for viewing .twbx file)
- Jupyter Notebook

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/your-username/heart-failure-prediction-ml.git
cd heart-failure-prediction-ml
```

2. **Create and activate conda environment**
```bash
conda create -n heart_ml python=3.9
conda activate heart_ml
```

3. **Install required packages**
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter joblib
```

### Running the Project

1. **Launch Jupyter Notebook**
```bash
jupyter notebook
```

2. **Open and run the notebook**
  - Navigate to `analysis_notebook/EDA_and_Modeling.ipynb`
   - Run all cells sequentially (Cell → Run All)

3. **View results**
   - Model metrics displayed in notebook
  - Trained model saved to `model/`
  - Predictions exported to `analysis_notebook/heart_failure_predictions_tableau.csv`

4. **Explore Tableau Dashboard**
  - Open `tableau_data/HFRPD.twbx` in Tableau Desktop
   - Interactive visualizations of predictions and clinical insights

---

## 📈 Key Results

### Model Performance Summary
The Logistic Regression model achieved the best balance between interpretability and performance:

- **Test Accuracy**: High predictive accuracy
- **R² Score**: Strong explanatory power
- **Clinical Relevance**: Feature coefficients provide interpretable insights

### Key Clinical Insights
Based on feature importance and model coefficients:

1. **Serum Creatinine**: Higher levels strongly indicate increased mortality risk
2. **Ejection Fraction**: Lower percentages correlate with worse outcomes
3. **Follow-up Time**: Longer survival times indicate lower risk
4. **Age**: Older patients show increased vulnerability
5. **Serum Sodium**: Abnormal levels associated with complications

### Risk Stratification
Patients are classified into risk categories based on predicted probabilities:
- **Low Risk**: < 30% probability
- **Medium Risk**: 30-70% probability
- **High Risk**: > 70% probability

---

## 📊 Tableau Dashboard

The interactive Tableau dashboard (`HFRPD.twbx`) includes:

- **Overview**: Patient demographics and outcome distribution
- **Risk Analysis**: Risk score distribution and classification
- **Clinical Factors**: Visualization of key predictors
- **Feature Comparison**: Survived vs. deceased patient profiles
- **Interactive Filters**: Age, gender, clinical conditions

---

## 🔬 Model Details

### Logistic Regression (Best Model)
```python
LogisticRegression(
    C=0.1,                  # Regularization strength
    penalty='l1',           # Lasso regularization
    solver='liblinear',     # Optimization algorithm
    max_iter=1000
)
```

### Feature Preprocessing
```python
# Continuous features standardized using StandardScaler
continuous_features = [
    'age', 'creatinine_phosphokinase', 'ejection_fraction',
    'platelets', 'serum_creatinine', 'serum_sodium', 'time'
]

# Binary features (0/1): 
# anaemia, diabetes, high_blood_pressure, sex, smoking
```

---

## 💡 Usage Examples

### Load Model and Make Predictions

```python
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

# Load trained model
model = joblib.load('models/best_model_logistic_regression.pkl')

# Load new patient data
new_patient = pd.DataFrame({
    'age': [65],
    'anaemia': [1],
    'creatinine_phosphokinase': [160],
    'diabetes': [1],
    'ejection_fraction': [20],
    'high_blood_pressure': [0],
    'platelets': [327000],
    'serum_creatinine': [2.7],
    'serum_sodium': [116],
    'sex': [0],
    'smoking': [0],
    'time': [8]
})

# Preprocess (standardize continuous features)
continuous_cols = ['age', 'creatinine_phosphokinase', 'ejection_fraction',
                   'platelets', 'serum_creatinine', 'serum_sodium', 'time']
scaler = StandardScaler()
new_patient[continuous_cols] = scaler.fit_transform(new_patient[continuous_cols])

# Predict
prediction = model.predict(new_patient)[0]
risk_score = model.predict_proba(new_patient)[0, 1]

print(f"Prediction: {'Death Event' if prediction == 1 else 'Survival'}")
print(f"Risk Score: {risk_score:.2%}")
```

---

## 📝 Methodology

### 1. Data Collection
- Sourced from Kaggle's Heart Failure Clinical Records Dataset
- 299 patients with complete clinical records
- No missing values detected

### 2. Exploratory Data Analysis
- Univariate analysis of all features
- Bivariate analysis: feature vs. target
- Correlation matrix for multicollinearity detection
- Class imbalance assessment

### 3. Feature Engineering
- Standardization of continuous variables
- No new features created (used raw clinical measurements)
- Maintained interpretability for clinical use

### 4. Model Training & Selection
- Grid search with cross-validation for hyperparameter tuning
- Comparison of 4 different algorithms
- Selection based on performance and interpretability

### 5. Model Evaluation
- Confusion matrix analysis
- Precision, Recall, F1-Score metrics
- R² score for explained variance
- ROC curve and AUC analysis

### 6. Deployment Preparation
- Model serialization using joblib
- Prediction pipeline documentation
- CSV export for dashboard integration

---

## 🔮 Future Enhancements

- [ ] Add feature importance visualization
- [ ] Implement SHAP values for model explainability
- [ ] Deploy model as REST API using Flask/FastAPI
- [ ] Create web interface for real-time predictions
- [ ] Incorporate additional datasets for larger sample size
- [ ] Experiment with deep learning models (LSTM, CNN)
- [ ] Add model monitoring and retraining pipeline
- [ ] Implement A/B testing framework for model versions

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👨‍💻 Author

**Akhil**
- Location: OneDrive\Desktop\HeartFailure
- Project: Heart Failure Risk Prediction Dashboard (HFRPD)

---

## 🙏 Acknowledgments

- Dataset provided by [Kaggle](https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data)
- Original research: Chicco, D., Jurman, G. Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone. BMC Medical Informatics and Decision Making 20, 16 (2020)
- Scikit-learn documentation and community
- Tableau Public for visualization tools

---

## 📧 Contact

For questions or collaboration opportunities, please open an issue or contact through GitHub.

---

## ⚕️ Medical Disclaimer

**IMPORTANT**: This project is for educational and research purposes only. The predictions made by this model should NOT be used for actual clinical decision-making without proper validation and oversight by qualified healthcare professionals. Always consult with medical experts for diagnosis and treatment decisions.

---

**Last Updated**: January 2026

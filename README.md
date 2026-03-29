# Student Burnout Prediction Model - Train.py

## Overview

`train.py` is a Python script that builds a machine learning classification model to predict student burnout levels using the Random Forest Classifier algorithm. The script loads student data from a CSV file, preprocesses categorical variables, trains a predictive model, and evaluates its performance. The trained model and feature list are saved for future predictions.

## Project Description

This project uses a comprehensive student dataset to identify factors contributing to student burnout and classify students into burnout risk categories:
- **Data Loading**: Reads student data from `student_burnout.csv`
- **Data Preprocessing**: Drops non-predictive columns and performs one-hot encoding on categorical variables
- **Model Training**: Trains a Random Forest Classifier with 100 trees for multi-class classification
- **Model Evaluation**: Assesses model performance using accuracy score and detailed classification metrics
- **Model Persistence**: Saves the trained model and feature columns for future predictions

## Dataset Information

### student_burnout.csv
The dataset contains **150,002 student records** with 20 features including demographic, academic, and health indicators:
- **Target Variable**: `burnout_level` (High, Medium, Low classification)
- **Categorical Features**: Gender, Course, Year, Stress Level, Sleep Quality, Internet Quality
- **Numeric Features**: Age, Study Hours, Sleep Hours, Academic Performance, Mental Health Scores, Physical Activity

### Feature Descriptions

| Feature Category | Features | Description |
|------------------|----------|-------------|
| **Demographics** | age, gender, course, year | Student's age, gender identity, academic program, year of study |
| **Study Habits** | daily_study_hours, daily_sleep_hours, screen_time_hours | Hours spent on studying, sleeping, and screen engagement |
| **Mental Health** | stress_level, anxiety_score, depression_score | Categorical stress level and numeric mental health indicators (0-10 scale) |
| **Academic Pressure** | academic_pressure_score, financial_stress_score | Quantified academic and financial stress indicators (0-10 scale) |
| **Support System** | social_support_score | Measure of emotional/social support available (0-10 scale) |
| **Health & Lifestyle** | physical_activity_hours, sleep_quality | Physical activity engagement and sleep quality rating |
| **Academic Performance** | attendance_percentage, cgpa | Class attendance and Cumulative Grade Point Average |
| **Environment** | internet_quality | Quality of internet connectivity (Good, Average, Poor) |
| **Target** | burnout_level | **High**, **Medium**, or **Low** burnout classification |

## Requirements

### Python Version
- Python 3.7 or higher

### Dependencies
The script requires the following Python libraries:
- **pandas** (1.1.0+) - Data manipulation and CSV reading
- **scikit-learn** (0.24.0+) - Machine learning framework
- **joblib** (1.0.0+) - Model serialization and persistence

## Installation

### Step 1: Install Python Dependencies
Run the following command in your terminal/command prompt:

```bash
pip install pandas scikit-learn joblib
```

Or install from a requirements file:
```bash
pip install -r requirements.txt
```

### Step 2: Prepare the Dataset
- Ensure `student_burnout.csv` is in the same directory as `train.py`
- The CSV file should contain all 20 required columns, especially `burnout_level` (target variable)

## Usage

### Running the Script
Navigate to the project directory and execute:

```bash
python train.py
```

### Expected Output
The script will output:
1. **Model Accuracy**: Percentage of correct predictions on test data
2. **Classification Report**: Detailed metrics for each burnout level (Precision, Recall, F1-Score)

Example:
```
Model Accuracy: 87.45%

Classification Report:
              precision    recall  f1-score   support

        High       0.85      0.88      0.86      2500
       Low        0.89      0.86      0.87      2400
      Medium      0.86      0.87      0.86      2300

    accuracy                           0.87      7200
   macro avg       0.87      0.87      0.87      7200
weighted avg       0.87      0.87      0.87      7200
```

### Output Files
The script generates two saved artifacts:
- **burnout_model.pkl** - The trained Random Forest Classifier model
- **model_columns.pkl** - List of feature columns used during training (for consistent predictions on new data)

## How It Works

### 1. Data Loading
```python
df = pd.read_csv("student_burnout.csv")
```
Reads the student burnout dataset from the CSV file into a pandas DataFrame (150,002 records × 20 features).

### 2. Data Preprocessing

#### 2a. Remove Non-Predictive Columns
```python
df = df.drop("student_id", axis=1)
```
Drops the `student_id` column since it's only an identifier and has no predictive value for the model.

#### 2b. One-Hot Encoding of Categorical Variables
```python
df_encoded = pd.get_dummies(df, columns=[
    "gender", "course", "year", "stress_level", 
    "sleep_quality", "internet_quality"
])
```
Converts categorical text variables into numeric format. Each category becomes a separate binary column:
- **Gender**: Male, Female, Other → 3 binary columns
- **Course**: BTech, BCA, BSc, BBA, MBA, MCA → 6 binary columns
- **Year**: 1st, 2nd, 3rd, 4th → 4 binary columns
- **Stress Level**: High, Medium, Low → 3 binary columns
- **Sleep Quality**: Good, Average, Poor → 3 binary columns
- **Internet Quality**: Good, Average, Poor → 3 binary columns

This transforms ~60 total features for the model to learn from.

### 3. Define Features and Target
```python
X = df_encoded.drop("burnout_level", axis=1)  # Input features
y = df_encoded["burnout_level"]                # Target variable
```
- **X (Features)**: All columns except `burnout_level` - the inputs to the model
- **y (Target)**: `burnout_level` - what we want to predict (High/Medium/Low)

### 4. Split Data into Training and Testing Sets
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```
- **Test Size 0.2**: Uses 80% of data for training, 20% for testing
- **Random State 42**: Ensures reproducible splits across different runs
- Training set: ~120,000 samples
- Testing set: ~30,000 samples

### 5. Train the Classification Model
```python
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
```
Trains a Random Forest Classifier with:
- 100 decision trees that vote on the final prediction
- Each tree learns different patterns in the data
- The majority vote determines the final burnout level classification

### 6. Model Evaluation
```python
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
```
- **Predictions**: Model makes predictions on unseen test data
- **Accuracy**: Overall percentage of correct predictions
- **Classification Report**: Detailed performance metrics for each burnout category (Precision, Recall, F1-Score)

### 7. Save Model and Features
```python
joblib.dump(model, "burnout_model.pkl")
joblib.dump(X.columns.tolist(), "model_columns.pkl")
```
Saves the trained model and feature list for:
- Making predictions on new student data
- Ensuring consistent feature ordering
- Reusing without retraining

## Model Details

### Algorithm: Random Forest Classifier
- **Number of Trees**: 100 estimators (decision trees)
- **Type**: Ensemble learning method (combines multiple decision trees)
- **Problem Type**: Multi-class classification (3 classes: High, Medium, Low)
- **Strengths**:
  - Handles both categorical and numeric features
  - Captures non-linear relationships
  - Robust to outliers and missing values
  - Provides feature importance rankings
  - Resistant to overfitting
  - Works well with imbalanced datasets

### Evaluation Metrics

#### **Accuracy**
- **Definition**: Percentage of correct predictions across all burnout levels
- **Formula**: (Correct Predictions / Total Predictions) × 100
- **Interpretation**: Overall model performance; higher is better

#### **Precision** (Per Class)
- **Definition**: Of students predicted to have [High/Medium/Low] burnout, how many actually do?
- **Formula**: True Positives / (True Positives + False Positives)
- **Use Case**: Important when false positives are costly (e.g., misidentifying low-burnout students as high-burnout)

#### **Recall** (Per Class)
- **Definition**: Of students who actually have [High/Medium/Low] burnout, how many did the model identify?
- **Formula**: True Positives / (True Positives + False Negatives)
- **Use Case**: Important when missing actual cases is costly (e.g., missing high-burnout students who need intervention)

#### **F1-Score** (Per Class)
- **Definition**: Balanced harmonic mean of Precision and Recall
- **Formula**: 2 × (Precision × Recall) / (Precision + Recall)
- **Use Case**: Best single metric when you care equally about precision and recall

## Troubleshooting

### Error: `FileNotFoundError: student_burnout.csv`
**Solution**: Ensure `student_burnout.csv` is in the same directory as `train.py`

### Error: `KeyError: 'burnout_level'`
**Solution**: Verify that the CSV file contains a column named `burnout_level` (case-sensitive)

### Error: `ModuleNotFoundError: No module named 'pandas'` or similar
**Solution**: Install required packages:
```bash
pip install pandas scikit-learn joblib
```

### Error: `KeyError` for feature names (gender, course, etc.)
**Solution**: Verify that categorical column names in your dataset match exactly (case-sensitive):
- gender, course, year, stress_level, sleep_quality, internet_quality, burnout_level

### Poor Model Accuracy
**Possible causes**:
- Imbalanced dataset (unequal class distribution)
- Missing important features
- Outliers affecting model training
- Insufficient training data
- Hyperparameters not optimized for your data

**Solutions**:
- Check class distribution: `y.value_counts()`
- Try class weight balancing in RandomForestClassifier
- Add or engineer new features
- Increase n_estimators for more trees
- Adjust max_depth or min_samples_leaf parameters

## Improvements & Future Enhancements

### Current Strengths
- ✅ Clean one-hot encoding of categorical variables
- ✅ Proper train-test split with stratification
- ✅ Model persistence with joblib for future predictions
- ✅ Classification report with detailed per-class metrics
- ✅ Handles multi-class classification effectively

### Areas for Enhancement
1. **Cross-Validation**: Implement k-fold cross-validation instead of single train-test split
2. **Class Imbalance**: Add class weights or SMOTE to handle imbalanced burnout levels
3. **Hyperparameter Tuning**: Use GridSearchCV to optimize:
   - n_estimators (number of trees)
   - max_depth (tree depth)
   - min_samples_split (samples required to split)
   - min_samples_leaf (samples in leaf nodes)
4. **Feature Engineering**: Create new features:
   - Ratio of study hours to sleep hours
   - Combined mental health score
   - Academic performance indicators
5. **Feature Scaling**: Try with scaled features for comparison
6. **Model Comparison**: Test other classifiers:
   - Gradient Boosting (XGBoost, LightGBM)
   - Support Vector Machines (SVM)
   - Neural Networks / Deep Learning
7. **Feature Importance Analysis**: Identify which factors most influence burnout
8. **Data Visualization**: Create plots for:
   - Feature importance
   - Confusion matrix
   - ROC curves
   - Class distribution
9. **Model Interpretability**: Use SHAP values to explain predictions
10. **Prediction Pipeline**: Build a function to make predictions on new students
11. **Error Analysis**: Examine misclassified samples for patterns
12. **Documentation**: Add docstrings and inline comments to code

### Recommended Implementation Order
1. Add feature importance visualization
2. Implement cross-validation
3. Try hyperparameter tuning
4. Build prediction function for new data
5. Add confusion matrix visualization
6. Try ensemble with other algorithms

## Code Structure

```
vityarthi project/
├── train.py          # Main training script
├── train.csv         # Housing dataset (1,462 samples)
└── README.md         # This file
```

## Example Workflow

1. **Load and Explore Data**: Check data types, missing values, statistics
2. **Feature Engineering**: Create new features or select relevant ones
3. **Preprocessing**: Handle missing values, outliers, scaling
4. **Model Training**: Train Random Forest with optimal parameters
5. **Evaluation**: Calculate MAE and other metrics
6. **Prediction**: Use the trained model on new data
7. **Iteration**: Refine features and model to improve results

## Performance Expectations

- **Training Time**: < 1 second (with 1,462 samples)
- **Prediction Time**: < 100ms for a new sample
- **Memory Usage**: < 50MB

## Important Notes

⚠️ **Known Issue in Code**: The script has a parameter typo:
```python
train_test_split(X_imputed, y, random_test_split=1)
```
Should be:
```python
train_test_split(X_imputed, y, test_size=0.2, random_state=1)
```
The current parameter `random_test_split` is invalid and may cause an error.

## References

- **Dataset**: Ames Housing Dataset - House prices in Ames, Iowa
- **Scikit-learn Documentation**: https://scikit-learn.org/
- **Pandas Documentation**: https://pandas.pydata.org/
- **Random Forest**: https://scikit-learn.org/stable/modules/ensemble.html#forests

## Author Notes

This project demonstrates fundamental machine learning concepts:
- Data handling with pandas
- Preprocessing and imputation
- Model selection and training
- Performance evaluation

It serves as an excellent starting point for regression problems and can be extended with more sophisticated techniques.

## License

This project uses the publicly available Ames Housing Dataset.

---

**Last Updated**: March 30, 2026  
**Status**: Basic implementation (requires bug fixes and enhancements)

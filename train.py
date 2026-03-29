import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# 1. Load your dataset
# Ensure your CSV file is named 'student_burnout.csv' in the same folder
df = pd.read_csv("student_burnout.csv")

# 2. Preprocessing
# Drop 'student_id' as it's just a label and doesn't help the model learn
df = df.drop("student_id", axis=1)

# Convert categorical text into numbers (One-Hot Encoding)
# This creates new columns for Gender, Course, Sleep_Quality, etc.
df_encoded = pd.get_dummies(
    df,
    columns=[
        "gender",
        "course",
        "year",
        "stress_level",
        "sleep_quality",
        "internet_quality",
    ],
)

# 3. Define Features (X) and Target (y)
X = df_encoded.drop("burnout_level", axis=1)
y = df_encoded["burnout_level"]

# 4. Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train the Random Forest Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate the model
y_pred = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 7. Save the model and the columns (needed for later prediction)
joblib.dump(model, "burnout_model.pkl")
joblib.dump(X.columns.tolist(), "model_columns.pkl")

print("Model and Feature List saved!")

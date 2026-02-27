# Predict pass/fail, grade, or dropout risk using student data

# Pass / Fail Prediction
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Dataset: [Hours_Studied, Attendance_Rate, Previous_Grades]
X = np.array([
    [8, 90, 95],
    [7, 85, 88],
    [6, 80, 85],
    [2, 30, 35],
    [3, 40, 45],
    [1, 25, 30],
    [5, 70, 75],
    [4, 60, 65]
])
print(X)

# Labels: 1 = Pass, 0 = Fail
y = np.array([1, 1, 1, 0, 0, 0, 1, 1])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Predict
y_pred = model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))

# Predict new student
new_student = np.array([[4, 70, 75]])
new_scaled = scaler.transform(new_student)

prediction = model.predict(new_scaled)
print("Predicted Pass (1) or Fail (0):", prediction[0])

# Grade Prediction
from sklearn.preprocessing import LabelEncoder

grades = np.array(["A","A","A","F","F","F","B","C"])

le = LabelEncoder()
y_grade = le.fit_transform(grades)

grade_model = LogisticRegression(max_iter=1000)
grade_model.fit(X, y_grade)

grade_prediction = le.inverse_transform(
    grade_model.predict(new_student)
)

print("Predicted Grade:", grade_prediction[0])

# Dropout Risk Prediction
from sklearn.ensemble import RandomForestClassifier

dropout_labels = np.array([0,0,0,2,2,2,1,1])

dropout_model = RandomForestClassifier()
dropout_model.fit(X, dropout_labels)

risk_prediction = dropout_model.predict(new_student)

risk_levels = ["Low", "Medium", "High"]
print("Predicted Dropout Risk:", risk_levels[risk_prediction[0]])
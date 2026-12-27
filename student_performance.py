
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Step 1: Create sample dataset
data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 5, 7, 9],
    "attendance": [50, 55, 60, 65, 70, 75, 80, 90, 58, 72, 85, 95],
    "performance": [
        "Low", "Low", "Low", "Medium",
        "Medium", "Medium", "High", "High",
        "Low", "Medium", "High", "High"
    ]
}

df = pd.DataFrame(data)

# Step 2: Separate input and output
X = df[["study_hours", "attendance"]]
y = df["performance"]

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Step 4: Create and train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 5: Test model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# Step 6: Predict new student performance
new_student = pd.DataFrame(
    [[6, 80]],
    columns=["study_hours", "attendance"]
)

result = model.predict(new_student)

print("Predicted Performance:", result[0])

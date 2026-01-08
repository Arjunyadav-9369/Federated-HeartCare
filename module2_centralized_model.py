import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load datasets
typical = pd.read_csv("typical.csv")
athletic = pd.read_csv("athletic.csv")
diver = pd.read_csv("diver.csv")

# Combine all data
data = pd.concat([typical, athletic, diver], ignore_index=True)

# Separate features and target
X = data.drop(["target", "user_type"], axis=1)
y = data["target"]

# 🔑 Convert categorical columns to numeric
X = pd.get_dummies(X, drop_first=True)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Centralized Model Accuracy:", accuracy)

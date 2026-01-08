from river.drift import ADWIN
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

# -----------------------------
# Create dummy models
# -----------------------------
def train_model(seed):
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        random_state=seed
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    return model

normal_model = train_model(1)
athletic_model = train_model(2)
diver_model = train_model(3)

# -----------------------------
# Drift Detector
# -----------------------------
drift_detector = ADWIN()

# -----------------------------
# Simulated heart rate stream
# -----------------------------
heart_rate_stream = (
    list(np.random.randint(60, 90, 40)) +     # Normal
    list(np.random.randint(100, 130, 40)) +   # Athletic
    list(np.random.randint(40, 55, 40))       # Diver
)

active_model = normal_model
current_state = "Normal"

# -----------------------------
# Monitoring Loop
# -----------------------------
for i, hr in enumerate(heart_rate_stream):
    drift_detector.update(hr)

    if drift_detector.drift_detected:
        if hr > 100:
            active_model = athletic_model
            current_state = "Athletic"
        elif hr < 55:
            active_model = diver_model
            current_state = "Diver"
        else:
            active_model = normal_model
            current_state = "Normal"

        print(f"⚠ Drift detected at index {i}")
        print(f"🔄 Switched to {current_state} Model\n")

print("✔ Model Switching Module Completed Successfully")


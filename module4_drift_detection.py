from river.drift import ADWIN
import numpy as np

# Initialize drift detector
drift_detector = ADWIN()

# Simulated heart rate stream
heart_rate_stream = list(np.random.randint(60, 100, 50)) + list(np.random.randint(110, 140, 50))

for i, value in enumerate(heart_rate_stream):
    drift_detector.update(value)

    if drift_detector.drift_detected:
        print(f"⚠ Concept Drift Detected at index {i}")
        break

print("✔ Drift Detection Module Completed Successfully")



import pandas as pd
import numpy as np

# Load dataset
data = pd.read_csv("heart.csv")

# ✔ Correct column name from YOUR dataset
HEART_RATE_COL = "Max_heart_rate"

def simulate_users(data):
    typical = data.copy()
    athletic = data.copy()
    diver = data.copy()

    # Typical users
    typical["user_type"] = "Typical"

    # Athletic users: lower heart rate
    athletic[HEART_RATE_COL] = athletic[HEART_RATE_COL] - np.random.randint(
        5, 15, size=len(athletic)
    )
    athletic["user_type"] = "Athletic"

    # Diver users: even lower heart rate
    diver[HEART_RATE_COL] = diver[HEART_RATE_COL] - np.random.randint(
        10, 20, size=len(diver)
    )
    diver["user_type"] = "Diver"

    return typical, athletic, diver


# Run simulation
typical, athletic, diver = simulate_users(data)

# Save files
typical.to_csv("typical.csv", index=False)
athletic.to_csv("athletic.csv", index=False)
diver.to_csv("diver.csv", index=False)

print("✔ Module 1 Completed Successfully")

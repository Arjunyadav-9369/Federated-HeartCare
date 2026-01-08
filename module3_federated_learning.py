import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Load client datasets
clients = {
    "Typical": pd.read_csv("typical.csv"),
    "Athletic": pd.read_csv("athletic.csv"),
    "Diver": pd.read_csv("diver.csv")
}

def train_local_model(client_data):
    # Separate features and target
    X = client_data.drop(["target", "user_type"], axis=1)
    y = client_data["target"]

    # Encode categorical variables
    X = pd.get_dummies(X, drop_first=True)

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Train local model
    model = LogisticRegression(max_iter=2000)
    model.fit(X, y)

    return model.coef_, model.intercept_

# Federated Learning Rounds
NUM_ROUNDS = 3

global_weights = None
global_bias = None

for round in range(NUM_ROUNDS):
    print(f"\n🔄 Federated Round {round + 1}")

    local_weights = []
    local_biases = []

    for client_name, client_data in clients.items():
        coef, intercept = train_local_model(client_data)
        local_weights.append(coef)
        local_biases.append(intercept)

        print(f"✔ Client {client_name} trained locally")

    # Federated Averaging
    global_weights = np.mean(local_weights, axis=0)
    global_bias = np.mean(local_biases, axis=0)

    print("🌐 Server aggregated model weights")

print("\n✔ Federated Learning Completed Successfully")


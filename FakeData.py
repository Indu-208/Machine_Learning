from sklearn.ensemble import IsolationForest
import numpy as np
transactions = np.array([
    [100], [150], [200], [250],
    [180], [220], [170], [300],
    [5000], [7000]
])
model = IsolationForest(contamination=0.2, random_state=42)
results = model.fit_predict(transactions)
for amount, result in zip(transactions, results):
    status = "Normal" if result == 1 else "Anomaly"
    print("Transaction:", amount[0], "->", status)

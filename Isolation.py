from sklearn.ensemble import IsolationForest
import numpy as np
data = np.array([
    [20, 30], [22, 32], [19, 28],
    [21, 31], [23, 29], [20, 33],
    [100, 150], [110, 160]
])
model = IsolationForest(
    contamination=0.25,
    random_state=42
)
model.fit(data)
results = model.predict(data)
for point, result in zip(data, results):
    status = "Normal" if result == 1 else "Anomaly"
    print(point, "->", status)

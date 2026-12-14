from sklearn.datasets import load_digits
from sklearn.model_selection import learning_curve
from sklearn.ensemble import RandomForestClassifier
import numpy as np
data = load_digits()
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
sizes, train_scores, test_scores = learning_curve(
    model,
    data.data,
    data.target,
    cv=5,
    train_sizes=np.linspace(0.2, 1.0, 5)
)
print("Learning Curve Results:")
for size, train, test in zip(
    sizes, train_scores.mean(axis=1), test_scores.mean(axis=1)):
    print("Samples:", size)
    print("Training Accuracy:", round(train, 3))
    print("Testing Accuracy:", round(test, 3))

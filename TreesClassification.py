from sklearn.ensemble import ExtraTreesClassifier
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
data = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target,
    test_size=0.25, random_state=42
)
model = ExtraTreesClassifier(
    n_estimators=150,
    random_state=42
)
model.fit(X_train, y_train)
print("Model Accuracy:", model.score(X_test, y_test) * 100)
print("Actual Digits:", y_test[:10])
print("Predicted Digits:", model.predict(X_test[:10]))

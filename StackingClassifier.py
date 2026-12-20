from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    data.data,
    data.target,
    test_size=0.2,
    random_state=42
)
estimators = [
    ("rf", RandomForestClassifier(random_state=42)),
    ("svm", SVC(probability=True)),
]
model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(max_iter=1000)
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Stacking Classifier Accuracy:",
      accuracy_score(y_test, predictions) * 100)
print("Actual Classes:", y_test[:5])
print("Predicted Classes:", predictions[:5])

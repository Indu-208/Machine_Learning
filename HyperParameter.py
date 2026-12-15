from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
data = load_iris()
X = data.data
y = data.target
parameters = {
    "n_estimators": [50, 100, 150],
    "max_depth": [3, 5, 10, None]
}
model = RandomForestClassifier(random_state=42)
grid = GridSearchCV(
    model,
    parameters,
    cv=5,
    scoring="accuracy"
)
grid.fit(X, y)
print("Best Parameters:", grid.best_params_)
print("Best Accuracy:", grid.best_score_)

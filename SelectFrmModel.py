from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
data = load_breast_cancer()
X = data.data
y = data.target
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
selector = SelectFromModel(
    model,
    threshold="median"
)
X_selected = selector.fit_transform(X, y)
print("Original Feature Count:", X.shape[1])
print("Selected Feature Count:", X_selected.shape[1])
print("\nSelected Features:")
for name, selected in zip(data.feature_names,selector.get_support()):
    if selected:
        print(name)

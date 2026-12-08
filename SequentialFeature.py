from sklearn.datasets import load_iris
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.neighbors import KNeighborsClassifier
data = load_iris()
X = data.data
y = data.target
model = KNeighborsClassifier(n_neighbors=5)
selector = SequentialFeatureSelector(
    model,
    n_features_to_select=2,
    direction="forward",
    cv=5
)
selector.fit(X, y)
print("Selected Features:")
for name, selected in zip(data.feature_names,selector.get_support()):
    if selected:
        print(name)

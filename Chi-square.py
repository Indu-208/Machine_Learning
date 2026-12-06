from sklearn.datasets import load_iris
from sklearn.feature_selection import SelectKBest, chi2
data = load_iris()
X = data.data
y = data.target
selector = SelectKBest(score_func=chi2, k=2)
X_selected = selector.fit_transform(X, y)
print("Original Features:", X.shape[1])
print("Selected Features:", X_selected.shape[1])
print("\nSelected Feature Names:")
for name, selected in zip(data.feature_names,selector.get_support()):
    if selected:
        print(name)

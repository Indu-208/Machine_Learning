from sklearn.datasets import load_iris
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
data = load_iris()
X = data.data
y = data.target
model = LogisticRegression(max_iter=1000)
selector = RFE(
    estimator=model,
    n_features_to_select=2
)
selector.fit(X, y)
print("Original Features:", X.shape[1])
print("Selected Features:")
for name, selected in zip(data.feature_names, selector.support_):
    if selected:
        print(name)
print("Feature Ranking:", selector.ranking_)

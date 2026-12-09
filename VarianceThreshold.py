import numpy as np
from sklearn.feature_selection import VarianceThreshold
X = np.array([
    [1, 10, 5],
    [1, 20, 5],
    [1, 30, 5],
    [1, 40, 5],
    [1, 50, 5]
])
selector = VarianceThreshold(threshold=0.1)
X_selected = selector.fit_transform(X)
print("Original Features:", X.shape[1])
print("Remaining Features:", X_selected.shape[1])
print("Selected Data:")
print(X_selected)
print("Selected Feature Indices:",
      selector.get_support(indices=True))

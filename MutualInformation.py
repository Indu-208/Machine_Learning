from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import mutual_info_classif
import pandas as pd
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
scores = mutual_info_classif(X, y, random_state=42)
result = pd.DataFrame({
    "Feature": X.columns,
    "Information Score": scores
})
result = result.sort_values(
    by="Information Score",
    ascending=False
)
print("Top 10 Important Features:")
print(result.head(10).to_string(index=False))

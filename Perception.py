from sklearn.linear_model import Perceptron
from sklearn.datasets import load_iris
data = load_iris()
X = data.data[:, :2]
y = (data.target == 0).astype(int)
model = Perceptron(random_state=42)
model.fit(X, y)
sample = [[5.1, 3.5]]
prediction = model.predict(sample)
print("Prediction:","Setosa" if prediction[0] == 1 else "Not Setosa")

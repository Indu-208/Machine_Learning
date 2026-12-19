from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
documents = [
    "Machine learning and artificial intelligence",
    "Deep learning uses neural networks",
    "Python programming and data science",
    "Football cricket and sports players",
    "Cricket tournament and football match",
    "Sports training and fitness activities"
]
vectorizer = CountVectorizer(stop_words="english")
X = vectorizer.fit_transform(documents)
model = LatentDirichletAllocation(
    n_components=2,
    random_state=42
)
model.fit(X)
words = vectorizer.get_feature_names_out()
for topic, components in enumerate(model.components_):
    top_words = components.argsort()[-5:][::-1]
    print("\nTopic", topic + 1)
    for index in top_words:
        print(words[index])

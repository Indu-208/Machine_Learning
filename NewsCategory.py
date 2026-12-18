from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
news = [
    "Team won the cricket championship",
    "Football players scored a goal",
    "Government announced new policies",
    "Election results were declared",
    "New smartphone launched",
    "Artificial intelligence technology is growing"
]
categories = [
    "Sports", "Sports",
    "Politics", "Politics",
    "Technology", "Technology"
]
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(news)
model = MultinomialNB()
model.fit(X, categories)
test_news = ["New AI smartphone technology released"]
prediction = model.predict(
    vectorizer.transform(test_news)
)
print("News:", test_news[0])
print("Category:", prediction[0])

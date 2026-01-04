import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

data = pd.read_csv("data.csv")

X = data["text"]
y_category = data["category"]
y_urgency = data["urgency"]

vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

category_model = MultinomialNB()
urgency_model = MultinomialNB()

category_model.fit(X_vec, y_category)
urgency_model.fit(X_vec, y_urgency)

joblib.dump(category_model, "category_model.pkl")
joblib.dump(urgency_model, "urgency_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("ML Model trained successfully")

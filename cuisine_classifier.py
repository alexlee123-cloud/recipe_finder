"""
Bonus experiment: predict a recipe's cuisine from its ingredients.
Uses the Kaggle "What's Cooking?" train.json (about 40k recipes, 20 cuisines).

Usage:
    python cuisine_classifier.py               # reads data/train.json
"""
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

PATH = sys.argv[1] if len(sys.argv) > 1 else "data/train.json"

df = pd.read_json(PATH)
# Same idea as the recommender: each recipe's ingredients become one text document.
text = df["ingredients"].apply(lambda items: " ".join(i.lower() for i in items))

X_train, X_test, y_train, y_test = train_test_split(
    text, df["cuisine"], test_size=0.2, random_state=42, stratify=df["cuisine"])

vectorizer = TfidfVectorizer(sublinear_tf=True)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000, C=5)
model.fit(X_train_vec, y_train)
predictions = model.predict(X_test_vec)

print(f"Recipes: {len(df):,}   Cuisines: {df['cuisine'].nunique()}")
print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}\n")
print(classification_report(y_test, predictions, zero_division=0))

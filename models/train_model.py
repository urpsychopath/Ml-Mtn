import joblib
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# chargement du model avec joblib
X, y = joblib.load("../data/processed/processed.pkl")
vectorizer = joblib.load("../data/processed/vector.pkl")

# Nettoyer les valeurs None/manquantes
mask = [val is not None for val in y]
X = X[mask]
y = np.array(y)[mask]

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# model 1
model = MultinomialNB()
model.fit(X_train, y_train)

# predire avec le model
y_pred = model.predict(X_test)

# evaluons l'accuracy du model
print(classification_report(y_test, y_pred))  # Corrigé: y_test en premier, y_pred en second

# sauvegarde du model
joblib.dump(model, "../data/processed/model.pkl")
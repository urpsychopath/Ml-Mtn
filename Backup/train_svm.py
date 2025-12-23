import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

print("=" * 50)
print("ENTRAÎNEMENT AVEC SVM")
print("=" * 50)

# Charger les données
print("\nChargement des données...")
df = pd.read_csv("training_data_mtn.csv")

print(f"Nombre total de données: {len(df)}")
print(df['sentiment'].value_counts())

X_text = df['Feedback'].values
y = df['sentiment'].values

# Vectorisation
print("\nVectorisation...")
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 3),
    min_df=1,
    max_df=0.95
)
X = vectorizer.fit_transform(X_text)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Données d'entraînement: {X_train.shape[0]}")
print(f"Données de test: {X_test.shape[0]}")

# Entraînement SVM
print("\nEntraînement du modèle SVM...")
model = SVC(kernel='linear', probability=True, C=1.0)
model.fit(X_train, y_train)

# Évaluation
y_pred = model.predict(X_test)
print("\n" + "=" * 50)
print("RÉSULTATS")
print("=" * 50)
print(classification_report(y_test, y_pred))

# Sauvegarder
print("\nSauvegarde...")
joblib.dump(model, "data/processed/model.pkl")
joblib.dump(vectorizer, "data/processed/vector.pkl")
print("Modèle SVM sauvegardé!")

# Test
print("\n" + "=" * 50)
print("TEST DE PRÉDICTION")
print("=" * 50)

test_phrases = [
    "J'adore la connexion MTN elle est rapide",
    "Le réseau est nul je suis déçu",
    "Je voudrais des informations sur les forfaits",
    "La wifi pocket s'épuise trop vite c'est horrible",
    "J'utilise la Home Box de MTN, le chargement se fait sans problème. Toutefois, la connexion est parfois indisponible.",
    "Je déteste cette box elle ne fonctionne jamais",
    "Je suis très satisfait de MTN MoMo",
    "Les frais de transaction sont trop élevés"
]

for phrase in test_phrases:
    X_test_phrase = vectorizer.transform([phrase])
    prediction = model.predict(X_test_phrase)[0]
    confidence = model.predict_proba(X_test_phrase).max()
    phrase_display = phrase[:55] + "..." if len(phrase) > 55 else phrase
    print(f"'{phrase_display}' → {prediction} ({confidence:.2%})")

print("\nTerminé!")

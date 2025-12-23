import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Charger les nouvelles données
print("=" * 50)
print("RÉENTRAÎNEMENT DU MODÈLE MTN")
print("=" * 50)

print(" Chargement des données...")
df = pd.read_csv(
    "training_data_mtn_complet.csv",
    encoding="utf-8",
    engine="python"
)

print(f"\nNombre total de données: {len(df)}")
print(f"\nRépartition des sentiments:")
print(df['sentiment'].value_counts())

# Séparer X et y
X_text = df['Feedback'].values
y = df['sentiment'].values

# Créer le vectorizer avec des paramètres optimisés pour le français
print("\nVectorisation des textes...")
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 3),  # Unigrammes, bigrammes et trigrammes
    min_df=1,
    max_df=0.95,
    sublinear_tf=True
)
X = vectorizer.fit_transform(X_text)

print(f"Nombre de features: {X.shape[1]}")

# Split des données
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nDonnées d'entraînement: {X_train.shape[0]}")
print(f"Données de test: {X_test.shape[0]}")

# Entraîner le modèle avec alpha optimisé
print("\nEntraînement du modèle Naive Bayes...")
model = MultinomialNB(alpha=0.1)
model.fit(X_train, y_train)

# Évaluation
y_pred = model.predict(X_test)
print("\n" + "=" * 50)
print("RÉSULTATS D'ÉVALUATION")
print("=" * 50)
print(classification_report(y_test, y_pred))

# Matrice de confusion
print("\nMatrice de confusion:")
print(confusion_matrix(y_test, y_pred))

# Sauvegarder le modèle et le vectorizer
print("\nSauvegarde du modèle...")
joblib.dump(model, "data/processed/model.pkl")
joblib.dump(vectorizer, "data/processed/vector.pkl")
joblib.dump((X, y), "data/processed/processed.pkl")

print("Modèle sauvegardé avec succès!")

# Test avec des phrases MTN spécifiques
print("\n" + "=" * 50)
print("TEST DE PRÉDICTION")
print("=" * 50)

test_phrases = [
    "J'adore la connexion MTN elle est rapide",
    "Le réseau est nul je suis déçu",
    "Je voudrais des informations sur les forfaits",
    "La wifi pocket s'épuise trop vite c'est horrible",
    "Excellent service je recommande MTN",
    "Je déteste cette box elle ne fonctionne jamais",
    "Quel est le prix de la Homebox",
    "La connexion est constamment interrompue",
    "Je suis très satisfait de MTN MoMo",
    "Les frais de transaction sont trop élevés",
    "Comment puis-je activer mon compte MoMo",
    "Le transfert d'argent a échoué je suis furieux"
]

print("\n{:<60} | {:<10} | {:<10}".format("Phrase", "Sentiment", "Confiance"))
print("-" * 85)

for phrase in test_phrases:
    X_test_phrase = vectorizer.transform([phrase])
    prediction = model.predict(X_test_phrase)[0]
    confidence = model.predict_proba(X_test_phrase).max()
    
    # Tronquer la phrase si trop longue
    phrase_display = phrase[:57] + "..." if len(phrase) > 60 else phrase
    print("{:<60} | {:<10} | {:.2%}".format(phrase_display, prediction, confidence))

print("\n" + "=" * 50)
print("RÉENTRAÎNEMENT TERMINÉ!")
print("=" * 50)

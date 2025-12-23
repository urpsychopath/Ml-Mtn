# ================================================================
# ANALYSE DE SENTIMENTS AVEC CAMEMBERT
# Explication ligne par ligne pour comprendre
# ================================================================

# ----------------------------------------------------------------
# ÉTAPE 1 : IMPORTER LES LIBRAIRIES
# ----------------------------------------------------------------

import pandas as pd  
# pandas = librairie pour manipuler des tableaux de données (comme Excel)
# On l'utilise pour lire le fichier CSV

import torch  
# torch = PyTorch, le "cerveau" qui fait les calculs
# C'est le moteur derrière CamemBERT

from torch.utils.data import Dataset, DataLoader  
# Dataset = format pour organiser nos données
# DataLoader = outil pour envoyer les données au modèle par petits paquets (batch)

from transformers import CamembertTokenizer, CamembertForSequenceClassification
# CamembertTokenizer = transforme le texte en chiffres que le modèle comprend
# CamembertForSequenceClassification = le modèle CamemBERT pour classifier du texte

from torch.optim import AdamW
# AdamW = l'optimiseur, c'est lui qui ajuste le modèle pour qu'il apprenne

from sklearn.model_selection import train_test_split
# train_test_split = sépare les données en 2 : entraînement (80%) et test (20%)

from sklearn.metrics import classification_report
# classification_report = affiche les résultats (precision, recall, f1-score)

import joblib
# joblib = pour sauvegarder des objets Python dans des fichiers

import numpy as np
# numpy = librairie pour les calculs mathématiques

# ----------------------------------------------------------------
# ÉTAPE 2 : VÉRIFIER SI ON A UN GPU
# ----------------------------------------------------------------

# GPU = carte graphique, beaucoup plus rapide que le CPU pour l'IA
# Si tu n'as pas de GPU, ça marchera quand même mais plus lentement

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# cuda = GPU NVIDIA
# cpu = processeur normal

print(f"🖥️ Utilisation de : {device}")
# Affiche "cuda" si tu as un GPU, sinon "cpu"

# ----------------------------------------------------------------
# ÉTAPE 3 : CHARGER LES DONNÉES
# ----------------------------------------------------------------

print("\n" + "="*50)
print("📂 ÉTAPE 1/6 : CHARGEMENT DES DONNÉES")
print("="*50)

# Lire le fichier CSV avec pandas
df = pd.read_csv("training_data_mtn.csv")

# Afficher combien de données on a
print(f"Nombre total de phrases : {len(df)}")
print(f"\nRépartition des sentiments :")
print(df["sentiment"].value_counts())

# ----------------------------------------------------------------
# ÉTAPE 4 : TRANSFORMER LES LABELS EN CHIFFRES
# ----------------------------------------------------------------

# Le modèle ne comprend pas "positif", "négatif", "neutre"
# Il faut les convertir en chiffres : 0, 1, 2

label_map = {
    "positif": 0,
    "négatif": 1,
    "neutre": 2
}

# Pour reconvertir les chiffres en texte à la fin
label_map_inverse = {
    0: "positif",
    1: "négatif",
    2: "neutre"
}

# Ajouter une colonne "label" avec les chiffres
df["label"] = df["sentiment"].map(label_map)

print(f"\nExemple de conversion :")
print(f"  'positif' → 0")
print(f"  'négatif' → 1")
print(f"  'neutre'  → 2")

# ----------------------------------------------------------------
# ÉTAPE 5 : SÉPARER DONNÉES D'ENTRAÎNEMENT ET DE TEST
# ----------------------------------------------------------------

# On garde 80% pour entraîner, 20% pour tester
X_train, X_test, y_train, y_test = train_test_split(
    df["Feedback"].values,  # Les textes
    df["label"].values,     # Les labels (0, 1, 2)
    test_size=0.2,          # 20% pour le test
    random_state=42,        # Graine aléatoire (pour avoir toujours le même split)
    stratify=df["label"].values  # Garder les mêmes proportions dans train et test
)

print(f"\nDonnées d'entraînement : {len(X_train)} phrases")
print(f"Données de test : {len(X_test)} phrases")

# ----------------------------------------------------------------
# ÉTAPE 6 : CHARGER LE TOKENIZER
# ----------------------------------------------------------------

print("\n" + "="*50)
print("🔤 ÉTAPE 2/6 : CHARGEMENT DU TOKENIZER")
print("="*50)

# Le tokenizer transforme le texte en "tokens" (morceaux de mots)
# Puis chaque token devient un chiffre

tokenizer = CamembertTokenizer.from_pretrained("camembert-base")
# "camembert-base" = on télécharge le tokenizer pré-entraîné par Facebook

print("Tokenizer CamemBERT chargé !")

# Exemple de tokenization
exemple = "J'adore MTN"
tokens = tokenizer.tokenize(exemple)
ids = tokenizer.encode(exemple)
print(f"\nExemple de tokenization :")
print(f"  Texte : '{exemple}'")
print(f"  Tokens : {tokens}")
print(f"  IDs : {ids}")

# ----------------------------------------------------------------
# ÉTAPE 7 : CRÉER UN DATASET PERSONNALISÉ
# ----------------------------------------------------------------

print("\n" + "="*50)
print("📦 ÉTAPE 3/6 : PRÉPARATION DES DONNÉES")
print("="*50)

# PyTorch a besoin d'un format spécial pour les données : Dataset
# On crée une classe qui hérite de Dataset

class SentimentDataset(Dataset):
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        """
        Initialisation du dataset
        - texts : liste des phrases
        - labels : liste des labels (0, 1, 2)
        - tokenizer : le tokenizer CamemBERT
        - max_length : longueur max d'une phrase (on coupe ou on complète)
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        """Retourne le nombre de phrases"""
        return len(self.texts)
    
    def __getitem__(self, idx):
        """
        Retourne une phrase tokenisée avec son label
        PyTorch appelle cette fonction pour chaque phrase
        """
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenizer la phrase
        encoding = self.tokenizer(
            text,
            truncation=True,        # Couper si trop long
            padding="max_length",   # Compléter avec des zéros si trop court
            max_length=self.max_length,
            return_tensors="pt"     # Retourner des tenseurs PyTorch
        )
        
        return {
            "input_ids": encoding["input_ids"].flatten(),
            # input_ids = les IDs des tokens (ex: [5, 234, 89, 12, ...])
            
            "attention_mask": encoding["attention_mask"].flatten(),
            # attention_mask = 1 pour les vrais mots, 0 pour le padding
            # Ex: [1, 1, 1, 1, 0, 0, 0, ...] = 4 vrais mots, le reste c'est du remplissage
            
            "label": torch.tensor(label, dtype=torch.long)
            # Le label converti en tenseur PyTorch
        }

# Créer les datasets
train_dataset = SentimentDataset(X_train, y_train, tokenizer)
test_dataset = SentimentDataset(X_test, y_test, tokenizer)

# Créer les DataLoaders (envoie les données par paquets de 8)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
# batch_size=8 : on envoie 8 phrases à la fois au modèle
# shuffle=True : on mélange les données à chaque époque

test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

print(f"Dataset d'entraînement créé : {len(train_dataset)} phrases")
print(f"Dataset de test créé : {len(test_dataset)} phrases")
print(f"Nombre de batchs d'entraînement : {len(train_loader)}")

# ----------------------------------------------------------------
# ÉTAPE 8 : CHARGER LE MODÈLE CAMEMBERT
# ----------------------------------------------------------------

print("\n" + "="*50)
print("🧠 ÉTAPE 4/6 : CHARGEMENT DU MODÈLE")
print("="*50)

# On charge CamemBERT pré-entraîné et on l'adapte pour 3 classes
model = CamembertForSequenceClassification.from_pretrained(
    "camembert-base",  # Modèle pré-entraîné par Facebook
    num_labels=3       # 3 classes : positif, négatif, neutre
)

# Envoyer le modèle sur le GPU (ou CPU)
model.to(device)

print("Modèle CamemBERT chargé !")
print(f"Nombre de paramètres : {sum(p.numel() for p in model.parameters()):,}")
# CamemBERT a environ 110 millions de paramètres !

# Optimiseur : c'est lui qui ajuste les paramètres pour que le modèle apprenne
optimizer = AdamW(model.parameters(), lr=2e-5)
# lr = learning rate = vitesse d'apprentissage
# 2e-5 = 0.00002 (très petit pour ne pas "casser" le modèle pré-entraîné)

# ----------------------------------------------------------------
# ÉTAPE 9 : ENTRAÎNEMENT
# ----------------------------------------------------------------

print("\n" + "="*50)
print("🏋️ ÉTAPE 5/6 : ENTRAÎNEMENT")
print("="*50)

num_epochs = 3  # On fait 3 passages sur toutes les données
# 1 époque = le modèle voit toutes les phrases une fois

for epoch in range(num_epochs):
    print(f"\n--- Époque {epoch+1}/{num_epochs} ---")
    
    model.train()  # Mettre le modèle en mode "entraînement"
    total_loss = 0
    
    for batch_idx, batch in enumerate(train_loader):
        # batch = un paquet de 8 phrases
        
        # Récupérer les données et les envoyer sur le GPU/CPU
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        
        # Remettre les gradients à zéro (important !)
        optimizer.zero_grad()
        
        # Passer les données dans le modèle
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        # Récupérer la perte (loss)
        # Plus la loss est basse, mieux le modèle prédit
        loss = outputs.loss
        total_loss += loss.item()
        
        # Rétropropagation : calculer comment ajuster les paramètres
        loss.backward()
        
        # Appliquer les ajustements
        optimizer.step()
        
        # Afficher la progression tous les 10 batchs
        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.4f}")
    
    # Afficher la loss moyenne de l'époque
    avg_loss = total_loss / len(train_loader)
    print(f"  Loss moyenne : {avg_loss:.4f}")

# ----------------------------------------------------------------
# ÉTAPE 10 : ÉVALUATION
# ----------------------------------------------------------------

print("\n" + "="*50)
print("📊 ÉTAPE 6/6 : ÉVALUATION")
print("="*50)

model.eval()  # Mettre le modèle en mode "évaluation" (désactive le dropout)

predictions = []
true_labels = []

# Désactiver le calcul des gradients (on n'entraîne plus)
with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        
        # Prédiction
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        
        # outputs.logits = les scores pour chaque classe
        # On prend la classe avec le score le plus élevé
        preds = torch.argmax(outputs.logits, dim=1)
        
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())

# Convertir les chiffres en noms
pred_labels = [label_map_inverse[p] for p in predictions]
true_labels_names = [label_map_inverse[t] for t in true_labels]

# Afficher les résultats
print("\nRésultats sur les données de test :")
print(classification_report(true_labels_names, pred_labels))

# ----------------------------------------------------------------
# ÉTAPE 11 : SAUVEGARDER LE MODÈLE
# ----------------------------------------------------------------

print("\n" + "="*50)
print("💾 SAUVEGARDE DU MODÈLE")
print("="*50)

# Sauvegarder le modèle et le tokenizer
model.save_pretrained("data/processed/camembert_model")
tokenizer.save_pretrained("data/processed/camembert_model")

# Sauvegarder le dictionnaire des labels
joblib.dump(label_map_inverse, "data/processed/label_map.pkl")

print("Modèle sauvegardé dans data/processed/camembert_model/")

# ----------------------------------------------------------------
# ÉTAPE 12 : TESTER DES PRÉDICTIONS
# ----------------------------------------------------------------

print("\n" + "="*50)
print("🧪 TEST DE PRÉDICTIONS")
print("="*50)

test_phrases = [
    "ça marche",
    "ça marche pas",
    "c'est nul",
    "J'adore la connexion MTN",
    "Le réseau est nul je suis déçu",
    "Je voudrais des informations sur les forfaits",
    "Le service est pas mal",
    "J'utilise la Home Box, ça marche bien mais parfois ça coupe",
    "Les frais de transaction sont trop élevés",
    "Merci c'est bon"
]

model.eval()

print("\n{:<60} | {:<10} | {:<10}".format("Phrase", "Sentiment", "Confiance"))
print("-" * 85)

for phrase in test_phrases:
    # Tokeniser la phrase
    inputs = tokenizer(
        phrase,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Prédire
    with torch.no_grad():
        outputs = model(**inputs)
        
        # Softmax pour avoir des probabilités (somme = 1)
        probs = torch.softmax(outputs.logits, dim=1)
        
        # Classe prédite
        pred = torch.argmax(probs, dim=1).item()
        
        # Confiance = probabilité de la classe prédite
        confidence = probs[0][pred].item()
    
    sentiment = label_map_inverse[pred]
    phrase_display = phrase[:57] + "..." if len(phrase) > 60 else phrase
    print(f"{phrase_display:<60} | {sentiment:<10} | {confidence:.2%}")

print("\n" + "="*50)
print("✅ TERMINÉ !")
print("="*50)
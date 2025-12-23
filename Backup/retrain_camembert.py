import os
import shutil
import joblib
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import CamembertTokenizer, CamembertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

print("=" * 60)
print("RÉENTRAÎNEMENT CAMEMBERT — MODE 3 CLASSES (mitigé -> neutre)")
print("=" * 60)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Utilisation de : {device}")

# ============================================================
# PARAMÈTRES
# ============================================================
DATA_FILE = "training_data_mtn_complet_fixed.csv"
SEP = ";"
ENCODING = "utf-8"

# >>> adapte si besoin (nom exact des colonnes dans ton CSV)
TEXT_COL = "Feedback"     # colonne contenant le texte
LABEL_COL = "sentiment"   # colonne contenant le label (positif/négatif/neutre/mitigé)

MODEL_BASE = "camembert-base"
OUT_DIR = "data/processed/camembert_model"
LABEL_MAP_PATH = "data/processed/label_map.pkl"

MAX_LEN = 128
BATCH_SIZE = 8
LR = 2e-5
NUM_EPOCHS = 3
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ============================================================
# [1/6] CHARGEMENT + NETTOYAGE DES DONNÉES
# ============================================================
print("\n[1/6] Chargement des données...")
df = pd.read_csv(DATA_FILE, sep=SEP, encoding=ENCODING)

# Vérif colonnes
missing = [c for c in [TEXT_COL, LABEL_COL] if c not in df.columns]
if missing:
    print("❌ Colonnes manquantes dans le CSV :", missing)
    print("👉 Colonnes disponibles :", list(df.columns))
    raise KeyError("Colonnes manquantes. Corrige TEXT_COL / LABEL_COL.")

# Nettoyage texte
df[TEXT_COL] = df[TEXT_COL].astype(str).str.replace("\n", " ").str.replace("\r", " ").str.strip()

# Nettoyage labels
df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip().str.lower()

# Fusion mitigé -> neutre
df[LABEL_COL] = df[LABEL_COL].replace("mitigé", "neutre")

# Garder uniquement les classes attendues
allowed = {"positif", "négatif", "neutre"}
df = df[df[LABEL_COL].isin(allowed)].copy()

print(f"Nombre total de phrases : {len(df)}")
print("\nRépartition des sentiments (après fusion) :")
print(df[LABEL_COL].value_counts())

# ============================================================
# ENCODAGE LABELS — 3 CLASSES FIXES
# ============================================================
label_map = {"positif": 0, "négatif": 1, "neutre": 2}
label_map_inverse = {v: k for k, v in label_map.items()}
num_labels = 3

df["label"] = df[LABEL_COL].map(label_map)

if df["label"].isna().any():
    print("❌ Il y a des labels inconnus après mapping.")
    print(df.loc[df["label"].isna(), LABEL_COL].value_counts())
    raise ValueError("Labels inconnus dans le dataset.")

# ============================================================
# SPLIT TRAIN / TEST
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    df[TEXT_COL].values,
    df["label"].values,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["label"].values
)

print(f"\nDonnées d'entraînement : {len(X_train)}")
print(f"Données de test        : {len(X_test)}")

# ============================================================
# [2/6] TOKENIZER
# ============================================================
print("\n[2/6] Chargement du tokenizer...")
tokenizer = CamembertTokenizer.from_pretrained(MODEL_BASE)

# ============================================================
# DATASET
# ============================================================
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

print("\n[3/6] Préparation des données...")
train_dataset = SentimentDataset(X_train, y_train, tokenizer, max_length=MAX_LEN)
test_dataset = SentimentDataset(X_test, y_test, tokenizer, max_length=MAX_LEN)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ============================================================
# [4/6] MODÈLE
# ============================================================
print("\n[4/6] Chargement du modèle CamemBERT...")
model = CamembertForSequenceClassification.from_pretrained(MODEL_BASE, num_labels=num_labels)
model.to(device)
optimizer = AdamW(model.parameters(), lr=LR)

# ============================================================
# [5/6] ENTRAÎNEMENT
# ============================================================
print("\n[5/6] Entraînement...")
for epoch in range(NUM_EPOCHS):
    model.train()
    total_loss = 0.0

    for batch_idx, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}/{NUM_EPOCHS} - Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.4f}")

    avg_loss = total_loss / max(1, len(train_loader))
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} - Loss moyenne : {avg_loss:.4f}")

# ============================================================
# [6/6] ÉVALUATION
# ============================================================
print("\n[6/6] Évaluation...")
model.eval()
predictions = []
true_labels = []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = torch.argmax(outputs.logits, dim=1)

        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())

pred_names = [label_map_inverse[p] for p in predictions]
true_names = [label_map_inverse[t] for t in true_labels]

print("\n" + "=" * 60)
print("RÉSULTATS")
print("=" * 60)
print(classification_report(true_names, pred_names, zero_division=0))

# ============================================================
# SAUVEGARDE PROPRE (évite le bug 3 vs 4)
# ============================================================
print("\nSauvegarde du modèle...")

if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)

model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
joblib.dump(label_map_inverse, LABEL_MAP_PATH)

print("✅ Modèle sauvegardé dans :", OUT_DIR)
print("✅ Label map sauvegardé dans :", LABEL_MAP_PATH)

# ============================================================
# TEST RAPIDE
# ============================================================
print("\n" + "=" * 60)
print("TEST DE PRÉDICTIONS (3 classes)")
print("=" * 60)

test_phrases = [
    "ça marche",
    "ça marche pas",
    "c'est nul",
    "J'adore la connexion MTN",
    "Le réseau est nul je suis déçu",
    "Je voudrais des informations",
    "La connexion est rapide mais la batterie se décharge vite",
    "J'utilise la Home Box, ça marche bien mais parfois ça coupe",
    "Le service est pas mal",
    "Bien que la connexion soit bonne, le forfait s'épuise trop vite"
]

model.eval()
for phrase in test_phrases:
    inputs = tokenizer(phrase, return_tensors="pt", truncation=True, padding=True, max_length=MAX_LEN)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        conf = probs[0][pred].item()

    print(f"'{phrase[:60]}' → {label_map_inverse[pred]} ({conf:.2%})")

print("\n" + "=" * 60)
print("TERMINÉ!")
print("=" * 60)

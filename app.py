from fastapi import FastAPI
import joblib
import torch
from transformers import CamembertTokenizer, CamembertForSequenceClassification
from pydantic import BaseModel
from database import get_new_feedback, insert_feedback
import mysql.connector

class Feed(BaseModel):
    name: str
    age: str
    sexe: str
    phone_number: str
    Email: str 
    feedback: str

# ============================================
# CHARGER LE MODÈLE CAMEMBERT
# ============================================
print("Chargement du modèle CamemBERT...")

# Vérifier si GPU disponible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Charger le tokenizer et le modèle sauvegardés
tokenizer = CamembertTokenizer.from_pretrained("data/processed/camembert_model")
model = CamembertForSequenceClassification.from_pretrained("data/processed/camembert_model")
model.to(device)
model.eval()  # Mode évaluation

# Charger le dictionnaire des labels
label_map_inverse = joblib.load("data/processed/label_map.pkl")

print(f"Modèle CamemBERT chargé sur : {device}")

# ============================================
# FONCTION DE PRÉDICTION
# ============================================
def predict_sentiment(text):
    """
    Prédit le sentiment d'un texte avec CamemBERT
    Retourne : (sentiment, confidence)
    """
    # Tokeniser le texte
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Prédire
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item()
    
    sentiment = label_map_inverse[pred]
    return sentiment, confidence

# ============================================
# API FASTAPI
# ============================================
app = FastAPI()

@app.get("/test")
def test():
    return {"message": "API CamemBERT fonctionne!"}

@app.get("/backend")
def classify_feedbacks():
    """
    Récupère tous les feedbacks non classifiés et les analyse avec CamemBERT
    """
    feedbacks = get_new_feedback()
    if not feedbacks:
        return {"message": "No Feedbacks entered!!!"}
    
    result = []
    for fb in feedbacks:
        text = fb["Feedback"]
        sentiment, confidence = predict_sentiment(text)
        
        # Mettre à jour la base de données
        conn = mysql.connector.connect(
            host="127.0.0.1",
            port=3306,
            user="root",
            password="",
            database="AKA"
        )
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE Client_Query SET sentiment=%s, confidence=%s, classified=1 WHERE Id=%s",
            (sentiment, float(confidence), fb["Id"])
        )
        conn.commit()
        conn.close()
        
        result.append({
            "id": fb["Id"],
            "feedback": text,
            "sentiment": sentiment,
            "confidence": float(confidence)
        })
    
    return {"message": "Classification done with CamemBERT!", "results": result}

@app.post("/predict")
def predict_single(text: str):
    """
    Prédit le sentiment d'un seul texte
    """
    sentiment, confidence = predict_sentiment(text)
    return {
        "text": text,
        "sentiment": sentiment,
        "confidence": confidence
    }

@app.post("/create_Feed")
async def create(feed: Feed):
    name = feed.name
    age = feed.age
    sexe = feed.sexe
    phone_number = feed.phone_number
    email = feed.Email
    feedback = feed.feedback

    print(name, age, sexe, phone_number, email, feedback)
    try:
        insert_feedback(name, age, sexe, feedback, phone_number, email)
        return {"message": "Feedback created successfully."}
    except Exception as e:
        print(e)
        return {"message": f"Error creating feedback: {str(e)}"}

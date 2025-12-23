from fastapi import FastAPI
import joblib
from pydantic import BaseModel
from database import get_new_feedback, Update_sent_conf, insert_feedback
import mysql.connector

class Feed(BaseModel):
    name: str
    age: str
    sexe: str
    phone_number: str
    Email: str 
    feedback: str


#chargeons les donnees 

model= joblib.load("data/processed/model.pkl")
vectorizer = joblib.load("data/processed/vector.pkl")


app=FastAPI()

@app.get("/test")
def fre():
    return {"message":"it's a testing."}

@app.get("/backend")
def back():
    first=get_new_feedback()
    if not first:
        return{"message":"No Feedbacks entered!!!"}
    
    result=[]
    for fb in first:
        text=fb["Feedback"]
        X = vectorizer.transform([text])
        prediction = model.predict(X)[0]
        confidence = model.predict_proba(X).max()
        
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
            (prediction, float(confidence), fb["Id"])
        )
        conn.commit()
        conn.close()
        
        result.append({
            "id": fb["Id"],
            "feedback": text,
            "sentiment": prediction,
            "confidence": float(confidence)
        })
    
    return {"message": "Classification done!", "results": result}

@app.post("/create_Feed")
async def create(feed: Feed):
    name = feed.name
    age = feed.age
    sexe = feed.sexe
    phone_number = feed.phone_number
    email = feed.Email
    feedback = feed.feedback

    print(name,age,sexe,phone_number,email,feedback)
    try:
        insert_feedback(name,age,sexe,feedback,phone_number,email)
        return {"message": "Feedback created successfully."}
    except Exception as e:
        print(e)
        return {"message": f"Error creating feedback: {str(e)}"}
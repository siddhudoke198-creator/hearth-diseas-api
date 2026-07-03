from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()
model = joblib.load("heart_model.joblib")

class HeartData(BaseModel):
    age: float
    sex: str
    cp: str
    trestbps: float
    chol: float
    fbs: bool
    restecg: str
    thalach: float
    exang: bool
    oldpeak: float
    slope: str
    ca: float
    thal: str

@app.post("/predict")
def predict(data: HeartData):
    prediction = model.predict(pd.DataFrame([data.model_dump()]))[0]
    return {
        "prediction": int(prediction),
        "result": "Heart Disease" if prediction == 1 else "No Heart Disease"
    }
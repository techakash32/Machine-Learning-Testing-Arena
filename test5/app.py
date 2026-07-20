from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


class CovidData(BaseModel):
    age: int
    gender: int
    fever: float
    cough: int
    city: int


@app.get("/")
def home():
    return {"message": "COVID Prediction API"}


@app.post("/predict")
def predict(data: CovidData):

    features = np.array([[
        data.age,
        data.gender,
        data.fever,
        data.cough,
        data.city
    ]])

    features = scaler.transform(features)

    prediction = model.predict(features)[0]

    return {
        "prediction": int(prediction)
    }
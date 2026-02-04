from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI()

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

class Passenger(BaseModel):
    sex: str
    pclass: str
    age: float
    fare: float
    sibsp: int
    parch: int
    embarked: str

@app.post("/predict")
def predict(data: Passenger):
    # encode inputs exactly as training
    sex = 1 if data.sex == "male" else 0
    pclass = int(data.pclass)
    embarked_map = {"S": 0, "C": 1, "Q": 2}
    embarked = embarked_map[data.embarked]

    X = np.array([[sex, pclass, data.age, data.fare, data.sibsp, data.parch, embarked]])
    X = scaler.transform(X)

    pred = model.predict(X)[0]
    return {"prediction": "Survived" if pred == 1 else "Did Not Survive"}


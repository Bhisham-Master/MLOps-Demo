from fastapi import FastAPI

from src.predict import predict_single
from .schemas import PassengerFeatures, PredictionResponse

app = FastAPI(title="Titanic Survival Prediction API")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(passenger: PassengerFeatures):
    pred_class, prob_survived = predict_single(passenger.dict())

    return PredictionResponse(
        survived=bool(pred_class),
        probability_survived=prob_survived,
    )

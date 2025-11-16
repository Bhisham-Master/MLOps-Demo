from pydantic import BaseModel, Field


class PassengerFeatures(BaseModel):
    Pclass: int = Field(
        ...,
        examples=[3],
        description="Ticket class (1, 2, or 3)",
    )
    Sex: str = Field(
        ...,
        examples=["male"],
        description="Sex of passenger (male/female)",
    )
    Age: float = Field(
        ...,
        examples=[22.0],
        description="Passenger age",
    )
    SibSp: int = Field(
        ...,
        examples=[1],
        description="Number of siblings/spouses aboard",
    )
    Parch: int = Field(
        ...,
        examples=[0],
        description="Number of parents/children aboard",
    )
    Fare: float = Field(
        ...,
        examples=[7.25],
        description="Ticket fare",
    )
    Embarked: str = Field(
        ...,
        examples=["S"],
        description="Port of Embarkation (C/Q/S)",
    )


class PredictionResponse(BaseModel):
    survived: bool = Field(..., description="True if model predicts survival")
    probability_survived: float = Field(
        ..., description="Predicted probability of survival (0–1)"
    )

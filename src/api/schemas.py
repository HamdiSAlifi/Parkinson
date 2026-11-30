"""Request/response API."""
from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """17 fitur. Alias = nama kolom asli dataset."""

    model_config = ConfigDict(populate_by_name=True, allow_inf_nan=False)

    age: float
    sex: int = Field(ge=0, le=1)
    test_time: float
    jitter_pct: float = Field(alias="Jitter(%)")
    jitter_abs: float = Field(alias="Jitter(Abs)")
    jitter_rap: float = Field(alias="Jitter:RAP")
    jitter_ppq5: float = Field(alias="Jitter:PPQ5")
    shimmer: float = Field(alias="Shimmer")
    shimmer_db: float = Field(alias="Shimmer(dB)")
    shimmer_apq3: float = Field(alias="Shimmer:APQ3")
    shimmer_apq5: float = Field(alias="Shimmer:APQ5")
    shimmer_apq11: float = Field(alias="Shimmer:APQ11")
    nhr: float = Field(alias="NHR")
    hnr: float = Field(alias="HNR")
    rpde: float = Field(alias="RPDE")
    dfa: float = Field(alias="DFA")
    ppe: float = Field(alias="PPE")


class Prediction(BaseModel):
    value: float
    lower: float
    upper: float


class PredictResponse(BaseModel):
    motor_UPDRS: Prediction
    total_UPDRS: Prediction

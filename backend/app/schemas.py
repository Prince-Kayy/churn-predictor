from pydantic import BaseModel, Field


class ChurnFeatures(BaseModel):
    tenure_months: int = Field(..., ge=0, le=120)
    monthly_charges: float = Field(..., ge=0)
    total_charges: float = Field(..., ge=0)
    contract_type: int = Field(..., ge=0, le=2, description="0=Month-to-month,1=One year,2=Two year")
    internet_service: int = Field(..., ge=0, le=2, description="0=None,1=DSL,2=Fiber")
    tech_support: int = Field(..., ge=0, le=1)
    online_security: int = Field(..., ge=0, le=1)


class PredictResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    decision_threshold: float

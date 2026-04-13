from pydantic import BaseModel, Field
from typing import List, Optional, Literal

class PredictionRequest(BaseModel):
    text: str = Field(..., description="The SMS text or the question for the chatbot")
    mode: Literal["sms", "chat"] = Field(..., description="Mode of operation: 'sms' for analysis, 'chat' for chatbot")

class PredictionResponse(BaseModel):
    scam_detected: Optional[bool] = None
    scam_type: Optional[str] = None
    confidence: Optional[float] = None
    explanation: Optional[List[str]] = None
    advice: str
    reporting: Optional[str] = None
    sources: List[str]
    mode: str
    answer: Optional[str] = None # For chatbot mode

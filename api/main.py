from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
from .schemas import PredictionRequest, PredictionResponse
from .predictor import ScamPredictor
from .rag_engine import RAGBridge

app = FastAPI(title="ScamShield AI API", description="AI-powered Scam SMS Detection & RAG Advice")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances for model caching
predictor = None
rag_bridge = None

@app.on_event("startup")
async def startup_event():
    global predictor, rag_bridge
    predictor = ScamPredictor()
    rag_bridge = RAGBridge()
    print("[INFO] Models and RAG engine loaded successfully.")

@app.get("/")
async def root():
    return {"message": "ScamShield AI API is running"}

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if not predictor or not rag_bridge:
        raise HTTPException(status_code=503, detail="Models are loading, please try again.")
    
    try:
        if request.mode == "sms":
            # 1. Run Classification Pipeline
            analysis = predictor.predict(request.text)
            
            # 2. If it's a scam, enrich with RAG advice
            if analysis["scam_detected"]:
                advice, reporting, sources = rag_bridge.get_advice(
                    analysis.get("raw_text", request.text), 
                    analysis["scam_type"]
                )
                
                return PredictionResponse(
                    scam_detected=True,
                    scam_type=analysis["scam_type"],
                    confidence=analysis["confidence"],
                    explanation=analysis["explanation"],
                    advice=advice,
                    reporting=reporting,
                    sources=sources,
                    mode="sms"
                )
            else:
                return PredictionResponse(
                    scam_detected=False,
                    scam_type="Legitimate",
                    confidence=analysis["confidence"],
                    explanation=[],
                    advice=analysis["advice"],
                    reporting=analysis["reporting"],
                    sources=[],
                    mode="sms"
                )
        
        elif request.mode == "chat":
            # Direct RAG Chat
            answer, sources = rag_bridge.get_chat_answer(request.text)
            return PredictionResponse(
                advice=answer, # Using advice field as primary answer for UI consistency
                answer=answer,
                sources=sources,
                mode="chat"
            )
            
    except Exception as e:
        print(f"[ERROR] Route Failure: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)

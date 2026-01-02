from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
from datetime import datetime

# Import modules
from app.chatbot import ChatbotEngine
from app.nlp import NLPProcessor
from app.database import get_db
from app.auth import get_current_user

app = FastAPI(
    title="AI Chatbot Assistant API",
    description="Intelligent conversational AI with NLP capabilities",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize chatbot engine
chatbot = ChatbotEngine()
nlp_processor = NLPProcessor()

# Request/Response Models
class ChatMessage(BaseModel):
    message: str
    user_id: str
    session_id: Optional[str] = None
    language: Optional[str] = "en"
    context: Optional[dict] = {}

class ChatResponse(BaseModel):
    success: bool
    data: dict
    metadata: dict

class TrainingData(BaseModel):
    intent: str
    examples: List[str]
    responses: List[str]

# Health Check
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0"
    }

# Chat Endpoints
@app.post("/api/chat/message", response_model=ChatResponse)
async def send_message(message: ChatMessage):
    """
    Send a message to the chatbot and get a response
    """
    try:
        # Process message through NLP pipeline
        processed = nlp_processor.process(message.message, message.language)
        
        # Generate response
        response = await chatbot.generate_response(
            message=message.message,
            user_id=message.user_id,
            session_id=message.session_id,
            intent=processed['intent'],
            entities=processed['entities'],
            sentiment=processed['sentiment']
        )
        
        return ChatResponse(
            success=True,
            data={
                "response": response['text'],
                "intent": processed['intent'],
                "confidence": processed['confidence'],
                "sentiment": processed['sentiment'],
                "entities": processed['entities'],
                "suggestions": response.get('suggestions', [])
            },
            metadata={
                "response_time": response['response_time'],
                "model_version": "1.0.0",
                "timestamp": datetime.utcnow().isoformat()
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/chat/history/{session_id}")
async def get_conversation_history(
    session_id: str,
    limit: int = 50,
    current_user: dict = Depends(get_current_user)
):
    """
    Retrieve conversation history for a session
    """
    try:
        history = await chatbot.get_history(session_id, limit)
        return {
            "success": True,
            "data": history,
            "count": len(history)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/chat/session/{session_id}")
async def clear_session(
    session_id: str,
    current_user: dict = Depends(get_current_user)
):
    """
    Clear conversation session
    """
    try:
        await chatbot.clear_session(session_id)
        return {
            "success": True,
            "message": "Session cleared successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat/feedback")
async def submit_feedback(
    session_id: str,
    message_id: str,
    rating: int,
    comment: Optional[str] = None
):
    """
    Submit feedback for a chatbot response
    """
    try:
        await chatbot.save_feedback(session_id, message_id, rating, comment)
        return {
            "success": True,
            "message": "Feedback submitted successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Training Endpoints
@app.post("/api/train/intent")
async def add_training_data(
    data: TrainingData,
    current_user: dict = Depends(get_current_user)
):
    """
    Add training data for intent classification
    """
    try:
        await chatbot.add_training_data(
            intent=data.intent,
            examples=data.examples,
            responses=data.responses
        )
        return {
            "success": True,
            "message": "Training data added successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/train/model")
async def train_model(
    current_user: dict = Depends(get_current_user)
):
    """
    Trigger model training
    """
    try:
        task_id = await chatbot.train_model()
        return {
            "success": True,
            "message": "Training started",
            "task_id": task_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/train/status/{task_id}")
async def get_training_status(
    task_id: str,
    current_user: dict = Depends(get_current_user)
):
    """
    Get training status
    """
    try:
        status = await chatbot.get_training_status(task_id)
        return {
            "success": True,
            "data": status
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Analytics Endpoints
@app.get("/api/analytics/conversations")
async def get_conversation_analytics(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    current_user: dict = Depends(get_current_user)
):
    """
    Get conversation analytics
    """
    try:
        analytics = await chatbot.get_conversation_analytics(start_date, end_date)
        return {
            "success": True,
            "data": analytics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/analytics/intents")
async def get_intent_distribution(
    current_user: dict = Depends(get_current_user)
):
    """
    Get intent distribution statistics
    """
    try:
        distribution = await chatbot.get_intent_distribution()
        return {
            "success": True,
            "data": distribution
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/analytics/sentiment")
async def get_sentiment_analysis(
    current_user: dict = Depends(get_current_user)
):
    """
    Get sentiment analysis statistics
    """
    try:
        sentiment = await chatbot.get_sentiment_analysis()
        return {
            "success": True,
            "data": sentiment
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Error Handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "timestamp": datetime.utcnow().isoformat()
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "timestamp": datetime.utcnow().isoformat()
        }
    )

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
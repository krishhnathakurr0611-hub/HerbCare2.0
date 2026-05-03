# ============================================================
# routes/chatbot_routes.py — AI Doctor Chatbot API Endpoints
# ============================================================

from pydantic import BaseModel
from typing import List, Optional
from fastapi import APIRouter, HTTPException

from services.chatbot_service import chatbot_service
from utils.logger import logger

router = APIRouter(prefix="/api/chatbot", tags=["AI Doctor Chatbot"])

class ChatMessage(BaseModel):
    role: str
    text: str

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[ChatMessage]] = []

@router.post("/chat")
async def chat_with_doctor(request: ChatRequest):
    """
    **Converse with the AI Plant Doctor.**
    Sends a message to the Gemini API and maintains context.
    """
    logger.info(f"Chatbot request received. Message length: {len(request.message)}")
    
    # Format history for Gemini
    formatted_history = []
    if request.history:
        # Add system prompt as the start of history if there are ongoing messages
        formatted_history.append({"role": "user", "parts": [chatbot_service.system_prompt]})
        formatted_history.append({"role": "model", "parts": ["Understood. I will act as the expert plant pathologist."]})
        for msg in request.history:
            role = "model" if msg.role == "assistant" else "user"
            formatted_history.append({"role": role, "parts": [msg.text]})

    try:
        reply = await chatbot_service.get_response(request.message, history=formatted_history if formatted_history else None)
        return {
            "status": "success",
            "reply": reply
        }
    except Exception as e:
        logger.error(f"Chat route error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
# services/chatbot_service.py — AI Doctor Chatbot via Gemini
# ============================================================

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google import genai
from google.genai import types
from config import settings
from utils.logger import logger

class ChatbotService:
    def __init__(self):
        self.api_key = getattr(settings, "gemini_api_key", "")
        if self.api_key:
            self.client = genai.Client(api_key=self.api_key)
        else:
            self.client = None
            logger.warning("No GEMINI_API_KEY set. Chatbot will run in mock mode.")

        self.system_prompt = (
            "You are an expert plant pathologist and AI Doctor for the HERB-CARE system. "
            "Your job is to answer questions strictly about plant diseases, herbal care, "
            "botanical health, fertilizers, and plant stress. "
            "Keep your responses concise, actionable, and formatted in Markdown."
        )

    async def get_response(self, user_message: str, history: list = None) -> str:
        """
        Send a message to the Gemini API and return the response.
        history is an optional list of dicts: [{"role": "user"/"model", "parts": ["text"]}]
        """
        if not self.client:
            return "Demo Mode 🌿: I am your AI Plant Doctor! Please configure GEMINI_API_KEY in the `.env` file to enable my full intelligence."

        try:
            formatted_history = []
            if history:
                for h in history:
                    parts = []
                    for p in h.get("parts", []):
                        parts.append(types.Part.from_text(text=str(p)))
                    formatted_history.append(types.Content(role=h["role"], parts=parts))

            # The new SDK recommends gemini-2.5-flash for common chatbot tasks
            chat = self.client.chats.create(
                model='gemini-2.5-flash',
                history=formatted_history if formatted_history else None,
                config=types.GenerateContentConfig(
                    system_instruction=self.system_prompt,
                )
            )
            
            response = chat.send_message(user_message)
            return response.text
        except Exception as e:
            logger.error(f"Chatbot failed: {e}")
            return "I'm having trouble connecting to my plant database right now. Please try again later."

chatbot_service = ChatbotService()

"""Text generation service using Google Gemini."""
import httpx
import logging
from typing import List, Dict, Any, Optional
from app.config import settings

logger = logging.getLogger(__name__)


class GenerationService:
    """Service for generating answers using Google Gemini."""
    
    def __init__(self):
        self.api_key = settings.google_api_key
        self.model = settings.generation_model
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"
        self.timeout = 60.0
    
    def generate_answer(
        self,
        question: str,
        context_passages: List[str],
        max_tokens: int = 1000
    ) -> str:
        """
        Generate an answer based on question and context.
        
        Args:
            question: The user's question
            context_passages: List of relevant passages from knowledge base
            max_tokens: Maximum tokens in the response
        
        Returns:
            Generated answer text
        
        Raises:
            Exception: If generation fails
        """
        # Construct context from passages
        context = "\n\n".join([
            f"[Context {i+1}]: {passage}"
            for i, passage in enumerate(context_passages)
        ])
        
        # Create prompt with RAG context
        prompt = f"""You are a helpful FAQ assistant. Answer the user's question based on the provided context from the knowledge base. If the context doesn't contain enough information to answer the question, say so clearly.

Context from knowledge base:
{context}

User Question: {question}

Please provide a clear, concise, and accurate answer based on the context above. If you reference specific information, indicate which context passage it came from."""

        try:
            response = httpx.post(
                f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}",
                json={
                    "contents": [{
                        "parts": [{
                            "text": prompt
                        }]
                    }],
                    "generationConfig": {
                        "maxOutputTokens": max_tokens,
                        "temperature": 0.7,
                        "topP": 0.95,
                        "topK": 40
                    },
                    "safetySettings": [
                        {
                            "category": "HARM_CATEGORY_HARASSMENT",
                            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                        },
                        {
                            "category": "HARM_CATEGORY_HATE_SPEECH",
                            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                        },
                        {
                            "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                        },
                        {
                            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                        }
                    ]
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            
            # Extract generated text
            if "candidates" in data and len(data["candidates"]) > 0:
                candidate = data["candidates"][0]
                if "content" in candidate and "parts" in candidate["content"]:
                    parts = candidate["content"]["parts"]
                    if len(parts) > 0 and "text" in parts[0]:
                        return parts[0]["text"].strip()
            
            # Check for safety blocks
            if "promptFeedback" in data:
                feedback = data["promptFeedback"]
                if "blockReason" in feedback:
                    raise ValueError(f"Content blocked: {feedback.get('blockReason')}")
            
            raise ValueError("Invalid response format from Gemini")
        
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error generating answer: {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise


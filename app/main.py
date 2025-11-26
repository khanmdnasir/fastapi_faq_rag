"""FastAPI application factory."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import faq
from app.logging import setup_logging
import logging

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title="RAG FAQ API",
        description="Retrieval-Augmented Generation FAQ system using Pinecone, OpenRouter, and Gemini",
        version="1.0.0",
    )
    
    # Setup logging
    setup_logging()
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include routers
    app.include_router(faq.router, prefix="/api", tags=["FAQ"])
    
    @app.get("/")
    async def root():
        """Root endpoint."""
        return {"message": "RAG FAQ API is running"}
    
    @app.get("/health")
    async def health():
        """Health check endpoint."""
        return {"status": "healthy"}
    
    return app


app = create_app()


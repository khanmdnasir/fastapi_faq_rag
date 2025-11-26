"""FAQ router for RAG-based question answering."""
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import logging
import time

from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStoreService
from app.services.generation import GenerationService

logger = logging.getLogger(__name__)

router = APIRouter()


class FAQQueryRequest(BaseModel):
    """Request model for FAQ query."""
    question: str = Field(..., min_length=1, max_length=1000, description="The user's question")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Number of context passages to retrieve")


class FAQQueryResponse(BaseModel):
    """Response model for FAQ query."""
    answer: str = Field(..., description="Generated answer to the question")
    context_passages: List[Dict[str, Any]] = Field(..., description="Retrieved context passages used for generation")
    question: str = Field(..., description="The original question")


# Dependency injection for services
def get_embedding_service() -> EmbeddingService:
    """Get embedding service instance."""
    return EmbeddingService()


def get_vector_store_service() -> VectorStoreService:
    """Get vector store service instance."""
    return VectorStoreService()


def get_generation_service() -> GenerationService:
    """Get generation service instance."""
    return GenerationService()


@router.post("/faq/query", response_model=FAQQueryResponse)
async def query_faq(
    request: FAQQueryRequest,
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store_service: VectorStoreService = Depends(get_vector_store_service),
    generation_service: GenerationService = Depends(get_generation_service),
) -> FAQQueryResponse:
    """
    Query the FAQ system with a question.
    
    This endpoint:
    1. Converts the question to an embedding
    2. Searches for similar passages in Pinecone
    3. Generates an answer using Gemini based on the retrieved context
    
    Args:
        request: The FAQ query request
        embedding_service: Embedding service dependency
        vector_store_service: Vector store service dependency
        generation_service: Generation service dependency
    
    Returns:
        FAQQueryResponse with answer and context
    
    Raises:
        HTTPException: If processing fails
    """
    start_time = time.time()
    try:
        logger.info(f"Processing FAQ query: {request.question}")
        
        # Step 1: Generate embedding for the question
        logger.debug("Generating question embedding...")
        question_embedding = embedding_service.get_embedding(request.question)
        
        # Step 2: Search for similar passages
        logger.debug("Searching for similar passages...")
        top_k = request.top_k if request.top_k is not None else None
        search_results = vector_store_service.search(
            query_vector=question_embedding,
            top_k=top_k
        )
        
        if not search_results:
            raise HTTPException(
                status_code=404,
                detail="No relevant passages found in the knowledge base"
            )
        
        # Extract text from search results
        context_passages = [result["text"] for result in search_results]
        
        # Step 3: Generate answer using Gemini
        logger.debug("Generating answer...")
        answer = generation_service.generate_answer(
            question=request.question,
            context_passages=context_passages
        )
        
        # Format response
        response = FAQQueryResponse(
            answer=answer,
            context_passages=[
                {
                    "text": result["text"],
                    "score": result["score"],
                    "id": result["id"]
                }
                for result in search_results
            ],
            question=request.question
        )
        
        execution_time = time.time() - start_time
        logger.info(f"FAQ query processed successfully in {execution_time:.3f} seconds")
        return response
    
    except HTTPException:
        execution_time = time.time() - start_time
        logger.warning(f"FAQ query failed in {execution_time:.3f} seconds")
        raise
    except ValueError as e:
        execution_time = time.time() - start_time
        logger.error(f"Validation error after {execution_time:.3f} seconds: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        execution_time = time.time() - start_time
        logger.error(f"Error processing FAQ query after {execution_time:.3f} seconds: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@router.get("/faq/stats")
async def get_faq_stats(
    vector_store_service: VectorStoreService = Depends(get_vector_store_service),
) -> Dict[str, Any]:
    """
    Get statistics about the FAQ knowledge base.
    
    Returns:
        Dictionary with index statistics
    """
    try:
        stats = vector_store_service.get_stats()
        return {"status": "success", "stats": stats}
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving stats: {str(e)}"
        )


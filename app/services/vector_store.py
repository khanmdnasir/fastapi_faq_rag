"""Vector store service using Pinecone."""
import logging
from typing import List, Dict, Any, Optional
from pinecone import Pinecone
from app.config import settings

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Service for vector similarity search using Pinecone."""
    
    def __init__(self):
        self.api_key = settings.pinecone_api_key
        self.index_name = settings.pinecone_index_name
        self.top_k = settings.top_k
        
        try:
            self.pc = Pinecone(api_key=self.api_key)
            self.index = self.pc.Index(self.index_name)
            logger.info(f"Connected to Pinecone index: {self.index_name}")
        except Exception as e:
            logger.error(f"Failed to connect to Pinecone: {e}")
            raise
    
    def search(
        self,
        query_vector: List[float],
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors in Pinecone.
        
        Args:
            query_vector: The query embedding vector
            top_k: Number of results to return (defaults to config value)
            filter: Optional metadata filter
        
        Returns:
            List of search results with metadata
        """
        if top_k is None:
            top_k = self.top_k
        
        try:
            results = self.index.query(
                vector=query_vector,
                top_k=top_k,
                include_metadata=True,
                filter=filter
            )
            
            # Format results
            formatted_results = []
            if "matches" in results:
                for match in results["matches"]:
                    formatted_results.append({
                        "id": match.get("id"),
                        "score": match.get("score"),
                        "text": match.get("metadata", {}).get("text", ""),
                        "metadata": match.get("metadata", {})
                    })
            
            logger.info(f"Found {len(formatted_results)} similar vectors")
            return formatted_results
        
        except Exception as e:
            logger.error(f"Error searching Pinecone: {e}")
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the Pinecone index.
        
        Returns:
            Dictionary with index statistics
        """
        try:
            stats = self.index.describe_index_stats()
            return stats
        except Exception as e:
            logger.error(f"Error getting index stats: {e}")
            raise


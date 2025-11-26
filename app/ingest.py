"""Knowledge base ingestion script for chunking, embedding, and uploading to Pinecone."""
import os
import sys
from pathlib import Path
from typing import List, Dict, Any
import hashlib
import logging

from pinecone import Pinecone, ServerlessSpec
from app.config import settings
from app.services.embeddings import EmbeddingService

logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Split text into overlapping chunks.
    
    Args:
        text: The text to chunk
        chunk_size: Maximum size of each chunk in characters
        chunk_overlap: Number of characters to overlap between chunks
    
    Returns:
        List of text chunks
    """
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        
        if end >= text_length:
            break
        
        start = end - chunk_overlap
    
    return chunks


def read_knowledge_base(file_path: str) -> str:
    """
    Read the knowledge base text file.
    
    Args:
        file_path: Path to the knowledge base file
    
    Returns:
        Content of the file as a string
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.error(f"Knowledge base file not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error reading knowledge base file: {e}")
        raise


def create_id(text: str) -> str:
    """
    Create a unique ID for a text chunk using hash.
    
    Args:
        text: The text chunk
    
    Returns:
        Unique hash-based ID
    """
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def initialize_pinecone_index() -> None:
    """
    Initialize Pinecone index if it doesn't exist.
    """
    pc = Pinecone(api_key=settings.pinecone_api_key)
    
    # Check if index exists
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    
    if settings.pinecone_index_name not in existing_indexes:
        logger.info(f"Creating Pinecone index: {settings.pinecone_index_name}")
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=1024,  # BAAI bge-large-en-v1.5 produces 1024-dimensional embeddings
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        logger.info(f"Index {settings.pinecone_index_name} created successfully")
    else:
        logger.info(f"Index {settings.pinecone_index_name} already exists")


def ingest_knowledge_base(knowledge_base_path: str, batch_size: int = 100) -> None:
    """
    Ingest knowledge base into Pinecone.
    
    Args:
        knowledge_base_path: Path to the knowledge base text file
        batch_size: Number of chunks to process in each batch
    """
    logger.info("Starting knowledge base ingestion...")
    
    # Initialize Pinecone index
    initialize_pinecone_index()
    
    # Read knowledge base
    logger.info(f"Reading knowledge base from: {knowledge_base_path}")
    text = read_knowledge_base(knowledge_base_path)
    
    # Chunk text
    logger.info(f"Chunking text (chunk_size={settings.chunk_size}, overlap={settings.chunk_overlap})")
    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    logger.info(f"Created {len(chunks)} chunks")
    
    # Initialize services
    embedding_service = EmbeddingService()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    index = pc.Index(settings.pinecone_index_name)
    
    # Process chunks in batches
    vectors_to_upsert = []
    
    for i, chunk in enumerate(chunks):
        try:
            # Generate embedding
            embedding = embedding_service.get_embedding(chunk)
            
            # Create vector record
            vector_id = create_id(chunk)
            vectors_to_upsert.append({
                "id": vector_id,
                "values": embedding,
                "metadata": {
                    "text": chunk,
                    "chunk_index": i,
                    "source": knowledge_base_path
                }
            })
            
            # Upsert in batches
            if len(vectors_to_upsert) >= batch_size:
                logger.info(f"Upserting batch of {len(vectors_to_upsert)} vectors...")
                index.upsert(vectors=vectors_to_upsert)
                vectors_to_upsert = []
        
        except Exception as e:
            logger.error(f"Error processing chunk {i}: {e}")
            continue
    
    # Upsert remaining vectors
    if vectors_to_upsert:
        logger.info(f"Upserting final batch of {len(vectors_to_upsert)} vectors...")
        index.upsert(vectors=vectors_to_upsert)
    
    logger.info("Knowledge base ingestion completed successfully!")


def main():
    """Main entry point for ingestion script."""
    # Default knowledge base path
    default_path = Path(__file__).parent.parent / "data" / "faq_corpus.txt"
    
    # Allow override via command line argument
    if len(sys.argv) > 1:
        knowledge_base_path = sys.argv[1]
    else:
        knowledge_base_path = str(default_path)
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    try:
        ingest_knowledge_base(knowledge_base_path)
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()


# RAG FAQ System

A Retrieval-Augmented Generation (RAG) based FAQ system built with FastAPI, Pinecone, OpenRouter (BAAI embeddings), and Google Gemini.

## Features

- **FastAPI** backend with automatic API documentation
- **Pinecone** vector database for semantic search
- **OpenRouter** with BAAI embedding models for generating embeddings
- **Google Gemini 2.5 Flash** for generating natural language answers
- **RAG pipeline** that retrieves relevant context and generates grounded answers

## Prerequisites

- Python 3.9+
- OpenRouter API key
- Pinecone API key and account
- Google API key (for Gemini)

## Installation

1. Clone the repository and navigate to the project directory:
```bash
cd openrouter_faq
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the project root with your API keys:
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=your_pinecone_environment_here  # Optional for Pinecone v5
PINECONE_INDEX_NAME=faq-index
GOOGLE_API_KEY=your_google_api_key_here
EMBEDDING_MODEL=baai/bge-large-en-v1.5
GENERATION_MODEL=gemini-2.0-flash-exp  # Or gemini-2.5-flash when available
CHUNK_SIZE=512
CHUNK_OVERLAP=50
TOP_K=5
```

## Usage

### 1. Ingest Knowledge Base

First, ingest your knowledge base into Pinecone:

```bash
python -m app.ingest
```

Or specify a custom knowledge base file:

```bash
python -m app.ingest path/to/your/knowledge_base.txt
```

This will:
- Read the knowledge base file
- Chunk the text into overlapping segments
- Generate embeddings using OpenRouter
- Upload vectors to Pinecone

### 2. Start the API Server

Run the FastAPI server:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

### 3. Query the FAQ

#### Using curl:

```bash
curl -X POST "http://localhost:8000/api/faq/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?"}'
```

#### Using Python:

```python
import requests

response = requests.post(
    "http://localhost:8000/api/faq/query",
    json={"question": "What is RAG?"}
)
print(response.json())
```

#### Response Format:

```json
{
  "answer": "RAG is a technique that combines...",
  "context_passages": [
    {
      "text": "RAG stands for Retrieval-Augmented Generation...",
      "score": 0.95,
      "id": "abc123"
    }
  ],
  "question": "What is RAG?"
}
```

### 4. API Documentation

Once the server is running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## API Endpoints

### POST `/api/faq/query`

Query the FAQ system with a question.

**Request Body:**
```json
{
  "question": "Your question here",
  "top_k": 5  // Optional: number of context passages (default: 5)
}
```

**Response:**
```json
{
  "answer": "Generated answer...",
  "context_passages": [...],
  "question": "Your question here"
}
```

### GET `/api/faq/stats`

Get statistics about the Pinecone index.

### GET `/health`

Health check endpoint.

## Project Structure

```
openrouter_faq/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── config.py            # Configuration settings
│   ├── logging.py           # Logging configuration
│   ├── ingest.py            # Knowledge base ingestion script
│   ├── routers/
│   │   ├── __init__.py
│   │   └── faq.py           # FAQ API endpoints
│   └── services/
│       ├── __init__.py
│       ├── embeddings.py    # OpenRouter embedding service
│       ├── vector_store.py  # Pinecone vector store service
│       └── generation.py   # Gemini generation service
├── data/
│   └── faq_corpus.txt       # Sample knowledge base
├── tests/
│   ├── __init__.py
│   └── test_faq_endpoint.py # API tests
├── requirements.txt
└── README.md
```

## Testing

Run tests with pytest:

```bash
pytest tests/
```

## Configuration

All configuration is managed through environment variables (see `.env` file):

- `OPENROUTER_API_KEY`: Your OpenRouter API key
- `PINECONE_API_KEY`: Your Pinecone API key
- `PINECONE_ENVIRONMENT`: Your Pinecone environment (optional for Pinecone v5)
- `PINECONE_INDEX_NAME`: Name of the Pinecone index (default: `faq-index`)
- `GOOGLE_API_KEY`: Your Google API key for Gemini
- `EMBEDDING_MODEL`: OpenRouter embedding model (default: `baai/bge-large-en-v1.5`)
- `GENERATION_MODEL`: Gemini model (default: `gemini-2.0-flash-exp`)
- `CHUNK_SIZE`: Text chunk size for ingestion (default: 512)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 50)
- `TOP_K`: Default number of passages to retrieve (default: 5)

## Best Practices

1. **Knowledge Base Quality**: Ensure your knowledge base is well-structured and contains clear, relevant information.

2. **Chunking**: Adjust `CHUNK_SIZE` and `CHUNK_OVERLAP` based on your content. Smaller chunks work better for precise retrieval, while larger chunks provide more context.

3. **Top-K Selection**: Balance between too few (may miss relevant info) and too many (may include noise). Start with 5 and adjust based on results.

4. **Error Handling**: The system includes comprehensive error handling and logging. Check logs for debugging.

5. **Security**: Never commit your `.env` file. Keep API keys secure.

## Troubleshooting

- **Index not found**: Make sure you've run the ingestion script first
- **API errors**: Verify all API keys are correct and have proper permissions
- **No results**: Check that your knowledge base contains relevant content
- **Poor answers**: Try adjusting `top_k` or improving knowledge base quality

## License

MIT


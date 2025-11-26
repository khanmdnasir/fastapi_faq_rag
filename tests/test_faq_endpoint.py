"""Tests for FAQ endpoint."""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch, MagicMock
from app.main import create_app


@pytest.fixture
def client():
    """Create test client."""
    app = create_app()
    return TestClient(app)


@pytest.fixture
def mock_embedding_service():
    """Mock embedding service."""
    service = Mock()
    service.get_embedding.return_value = [0.1] * 1024  # Mock 1024-dim embedding
    return service


@pytest.fixture
def mock_vector_store_service():
    """Mock vector store service."""
    service = Mock()
    service.search.return_value = [
        {
            "id": "test_id_1",
            "score": 0.95,
            "text": "This is a test context passage about RAG.",
            "metadata": {}
        },
        {
            "id": "test_id_2",
            "score": 0.90,
            "text": "RAG stands for Retrieval-Augmented Generation.",
            "metadata": {}
        }
    ]
    return service


@pytest.fixture
def mock_generation_service():
    """Mock generation service."""
    service = Mock()
    service.generate_answer.return_value = "RAG is a technique that combines information retrieval with language generation."
    return service


def test_faq_query_success(
    client,
    mock_embedding_service,
    mock_vector_store_service,
    mock_generation_service
):
    """Test successful FAQ query."""
    with patch('app.routers.faq.get_embedding_service', return_value=mock_embedding_service), \
         patch('app.routers.faq.get_vector_store_service', return_value=mock_vector_store_service), \
         patch('app.routers.faq.get_generation_service', return_value=mock_generation_service):
        
        response = client.post(
            "/api/faq/query",
            json={"question": "What is RAG?"}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "context_passages" in data
        assert "question" in data
        assert data["question"] == "What is RAG?"
        assert len(data["context_passages"]) > 0


def test_faq_query_with_top_k(
    client,
    mock_embedding_service,
    mock_vector_store_service,
    mock_generation_service
):
    """Test FAQ query with custom top_k."""
    with patch('app.routers.faq.get_embedding_service', return_value=mock_embedding_service), \
         patch('app.routers.faq.get_vector_store_service', return_value=mock_vector_store_service), \
         patch('app.routers.faq.get_generation_service', return_value=mock_generation_service):
        
        response = client.post(
            "/api/faq/query",
            json={"question": "What is RAG?", "top_k": 3}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert len(data["context_passages"]) <= 3


def test_faq_query_empty_question(client):
    """Test FAQ query with empty question."""
    response = client.post(
        "/api/faq/query",
        json={"question": ""}
    )
    
    assert response.status_code == 422  # Validation error


def test_faq_query_no_results(
    client,
    mock_embedding_service,
    mock_vector_store_service,
    mock_generation_service
):
    """Test FAQ query when no results are found."""
    mock_vector_store_service.search.return_value = []
    
    with patch('app.routers.faq.get_embedding_service', return_value=mock_embedding_service), \
         patch('app.routers.faq.get_vector_store_service', return_value=mock_vector_store_service), \
         patch('app.routers.faq.get_generation_service', return_value=mock_generation_service):
        
        response = client.post(
            "/api/faq/query",
            json={"question": "What is something not in the knowledge base?"}
        )
        
        assert response.status_code == 404


def test_faq_stats_endpoint(client, mock_vector_store_service):
    """Test FAQ stats endpoint."""
    mock_vector_store_service.get_stats.return_value = {"total_vector_count": 100}
    
    with patch('app.routers.faq.get_vector_store_service', return_value=mock_vector_store_service):
        response = client.get("/api/faq/stats")
        
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "stats" in data


def test_root_endpoint(client):
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_endpoint(client):
    """Test health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


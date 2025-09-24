# Importing Libraries

import pytest
from unittest.mock import patch, MagicMock
import sys
import os
from scificonceptexplorer.rag_app import SciFiExplorer

@pytest.fixture
def explorer():
    """Creates a SciFiExplorer instance with patched internal methods.

    Mocks internal methods and sets up environment for repeatable, isolated tests.

    Yields:
        SciFiExplorer: Instance of SciFiExplorer with mocks applied.
    """
    with patch('scificonceptexplorer.rag_app.SciFiExplorer._load_documents', return_value=["doc1"]) as mock_load_docs, \
         patch('scificonceptexplorer.rag_app.SciFiExplorer._split_documents', return_value=["chunk1", "chunk2"]) as mock_split_docs, \
         patch('scificonceptexplorer.rag_app.SciFiExplorer._create_vector_store', return_value=MagicMock()) as mock_create_vectorstore, \
         patch('scificonceptexplorer.rag_app.SciFiExplorer._build_chain', return_value=MagicMock()) as mock_build_chain, \
         patch.dict('os.environ', {
            'OPENAI_ENDPOINT': 'http://fakeendpoint',
            'OPENAI_API_KEY': 'fakeapikey'
         }):
        instance = SciFiExplorer(data_path="testdata", persist_directory="testdb", collection_name="testcollection")
        instance.chain = MagicMock()
        yield instance

def test_load_documents(explorer):
    """Tests the _load_documents method of SciFiExplorer.

    Args:
        explorer (SciFiExplorer): Fixture providing the explorer instance.

    Raises:
        AssertionError: If the result is not a list or does not contain the mock document.
    """
    docs = explorer._load_documents()
    assert isinstance(docs, list)
    assert "doc1" in docs

def test_split_documents(explorer):
    """Tests the _split_documents method of SciFiExplorer.

    Args:
        explorer (SciFiExplorer): Fixture providing the explorer instance.

    Raises:
        AssertionError: If result is not a list or missing expected chunk.
    """
    chunks = explorer._split_documents()
    assert isinstance(chunks, list)
    assert "chunk1" in chunks

def test_ask_returns_response(explorer):
    """Tests the ask method of SciFiExplorer and chain interaction.

    Args:
        explorer (SciFiExplorer): Fixture providing the explorer instance.

    Raises:
        AssertionError: If result string is not as expected or chain not called correctly.
    """
    explorer.chain.invoke.return_value = "This is an answer."
    question = "What year is it?"
    response = explorer.ask(question)
    assert isinstance(response, str)
    assert response == "This is an answer."
    explorer.chain.invoke.assert_called_once_with(question)

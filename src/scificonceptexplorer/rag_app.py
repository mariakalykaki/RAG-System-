# Importing libraries
import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Logger Setup 
def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )


class SciFiExplorer:
    """
    Loads documents, creates a vector store, and answers questions
    about document content using a retrieval-augmented generation (RAG) chain.

    Args:
        data_path (str, optional): Path to the directory containing text documents. Defaults to "data".
        persist_directory (str, optional): Directory to save the ChromaDB vector store. Defaults to "db/chroma_db".
        collection_name (str, optional): The name of the collection in ChromaDB. Defaults to "doc_demo".
    
    Attributes:
        data_path (str): Location of text documents.
        persist_directory (str): Directory to store the ChromaDB vector store.
        collection_name (str): ChromaDB collection name.
        llm (ChatOpenAI): OpenAI chat model instance.
        embeddings_model (OpenAIEmbeddings): Embeddings model.
        text_splitter (RecursiveCharacterTextSplitter): Tool for splitting documents.
        documents (list): Loaded documents.
        doc_chunks (list): Split document chunks.
        vector_store (Chroma): Vector store holding embeddings.
        retriever: Retriever for querying the vector store.
        chain: LCEL chain for RAG Q&A.
    """

    def __init__(self, data_path="data", persist_directory="db/chroma_db", collection_name="doc_demo"):
        """
        Initializes the SciFiExplorer instance by configuring logging, loading environment variables,
        setting up LLM and embeddings, loading and chunking documents, creating the vector store,
        and assembling the RAG chain.

        Args:
            data_path (str, optional): Path to the directory containing text documents.
            persist_directory (str, optional): Directory to save the ChromaDB vector store.
            collection_name (str, optional): The name of the collection in ChromaDB.

        Raises:
            Exception: If initialization fails due to missing files, credentials, or other errors.
        """
        setup_logger()
        load_dotenv()
        logging.info("Initializing SciFiExplorer...")

        self.data_path = data_path
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        self._initialize_models()
        self.documents = self._load_documents()
        self.doc_chunks = self._split_documents()
        self.vector_store = self._create_vector_store()
        self.retriever = self.vector_store.as_retriever()
        self.chain = self._build_chain()
        logging.info("SciFiExplorer initialized successfully.")

    def _initialize_models(self):
        """
        Initializes the LLM, the embeddings model and text splitter.

        Raises:
            ValueError: If OpenAI API key or endpoint are not set in the environment.
        """
        logging.info("Initializing models and text splitter...")
        self.llm = ChatOpenAI(
            model_name="gpt-4-turbo",
            openai_api_base=os.getenv("OPENAI_ENDPOINT"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0,
        )
        self.embeddings_model = OpenAIEmbeddings(
            model="text-embedding-3-small",
            base_url=os.getenv("OPENAI_ENDPOINT"),
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

    def _load_documents(self):
        """
        Loads text documents from self.data_path.

        Returns:
            list: List of loaded documents.

        Raises:
            FileNotFoundError: If the data_path directory or text files are missing.
        """
        logging.info(f"Loading documents from '{self.data_path}'...")
        documents = []
        for file in Path(self.data_path).glob("*.txt"):
            loader = TextLoader(str(file), encoding="utf-8")
            documents.extend(loader.load())
        logging.info(f"Loaded {len(documents)} documents.")
        return documents

    def _split_documents(self):
        """
        Splits loaded documents into smaller chunks for embedding.

        Returns:
            list: List of document chunks.
        """
        logging.info("Splitting documents into chunks...")
        doc_chunks = self.text_splitter.split_documents(self.documents)
        logging.info(f"Created {len(doc_chunks)} chunks.")
        return doc_chunks

    def _create_vector_store(self):
        """
        Creates and persists a ChromaDB vector store using document chunks and embeddings.

        Returns:
            Chroma: The generated vector store object.

        Raises:
            Exception: If vector store creation fails.
        """
        logging.info("Creating and persisting vector store...")
        vector_store = Chroma.from_documents(
            documents=self.doc_chunks,
            embedding=self.embeddings_model,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
        )
        return vector_store

    def _build_chain(self):
        """
        Constructs the LangChain Expression Language (LCEL) chain for retrieval-augmented generation.

        Returns:
            LCELChain: RAG chain object configured for Q&A.

        Raises:
            Exception: If chain creation fails due to model, retriever, or prompt issues.
        """
        logging.info("Building the RAG chain...")
        prompt = ChatPromptTemplate.from_template(
            """
            You are a helpful and creative assistant. 
            Answer the question strictly based on the provided context. 
            If the context does not contain the answer, reply:
            "The answer cannot be found in the provided stories."

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
        )
        chain = (
            {"context": self.retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain

    def ask(self, question: str) -> str:
        """
        Answers a question using the RAG chain, based on loaded documents.

        Args:
            question (str): The question to ask.

        Returns:
            str: The generated answer string.

        Raises:
            Exception: If chain invocation fails.
        """
        logging.info(f"Invoking chain with question: '{question}'")
        response = self.chain.invoke(question)
        return response

if __name__ == '__main__':
    try:
        explorer = SciFiExplorer(data_path="data")
        question = "What do you think year 2889 will look like?"
        response = explorer.ask(question)
        
        print("\n" + "="*50)
        print(f"Question: {question}")
        print(f"Answer: {response}")
        print("="*50 + "\n")

    except Exception as e:
        logging.error(f"An error occurred: {e}")

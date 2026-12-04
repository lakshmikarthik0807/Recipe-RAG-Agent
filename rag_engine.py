"""
rag_engine.py — Document ingestion, vector store management, and RAG pipeline
Uses updated LangChain v1.x / langchain-classic imports for Python 3.13 compatibility.
LLM is initialized lazily (on first query) so the Flask server can start even if
WatsonX credentials/project are not yet fully provisioned.
"""
import os
import shutil
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_ibm import WatsonxLLM
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

import config


# ── Prompt template for recipe generation ────────────────────────────────────
RECIPE_PROMPT_TEMPLATE = """You are a helpful recipe assistant. Use the following context from uploaded recipe documents to answer the user's question.
If the context contains relevant recipes or cooking information, use it to provide a detailed, helpful answer.
If you cannot find the information in the context, say so clearly and provide a general helpful response.

Context from uploaded documents:
{context}

User Question: {question}

Please provide a detailed, helpful answer about the recipe or cooking topic. If generating a recipe, include:
- Recipe name and description
- Ingredients with quantities
- Step-by-step instructions
- Cooking tips if relevant

Answer:"""

RECIPE_PROMPT = PromptTemplate(
    template=RECIPE_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


class RAGEngine:
    """Manages document ingestion, FAISS vector store, and WatsonX LLM querying."""

    def __init__(self):
        self.embeddings = None
        self.vector_store = None
        self.llm = None
        self.llm_error = None        # stores init error message if LLM fails
        self.qa_chain = None
        self._init_embeddings()
        self._init_llm_safe()
        self._load_existing_store()

    # ── Initialization ────────────────────────────────────────────────────────

    def _init_embeddings(self):
        """Load local sentence-transformer embeddings (no API key needed)."""
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _init_llm_safe(self):
        """
        Connect to IBM WatsonX LLM.
        On failure, records the error but does NOT crash — the app can still run
        and display documents; queries will return a helpful error message.
        """
        try:
            parameters = {
                GenParams.DECODING_METHOD: "greedy",
                GenParams.MIN_NEW_TOKENS: 50,
                GenParams.MAX_NEW_TOKENS: 1024,
                GenParams.STOP_SEQUENCES: ["Human:", "User:"],
                GenParams.TEMPERATURE: 0.7,
                GenParams.REPETITION_PENALTY: 1.1,
            }
            self.llm = WatsonxLLM(
                model_id=config.WATSONX_MODEL_ID,
                url=config.WATSONX_URL,
                apikey=config.WATSONX_API_KEY,
                project_id=config.WATSONX_PROJECT_ID,
                params=parameters,
            )
            self.llm_error = None
            print("  [OK] WatsonX LLM initialized successfully.")
        except Exception as exc:
            self.llm = None
            self.llm_error = str(exc)
            print("  [WARN] WatsonX LLM init failed (app will still run). Check /api/stats for details.")

    def _load_existing_store(self):
        """Load persisted FAISS index if it exists."""
        if os.path.exists(config.VECTOR_STORE_DIR):
            try:
                self.vector_store = FAISS.load_local(
                    config.VECTOR_STORE_DIR,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
                self._build_qa_chain()
            except Exception:
                self.vector_store = None

    def _build_qa_chain(self):
        """Build the RetrievalQA chain from the current vector store."""
        if self.vector_store is None or self.llm is None:
            return
        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": config.TOP_K_RESULTS},
        )
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": RECIPE_PROMPT},
            return_source_documents=True,
        )

    # ── Document processing ───────────────────────────────────────────────────

    def _load_document(self, file_path: str):
        """Load a document based on its extension."""
        ext = file_path.rsplit(".", 1)[-1].lower()
        if ext == "pdf":
            loader = PyPDFLoader(file_path)
        elif ext == "txt":
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == "docx":
            loader = Docx2txtLoader(file_path)
        else:
            raise ValueError(f"Unsupported file type: .{ext}")
        return loader.load()

    def ingest_document(self, file_path: str) -> dict:
        """
        Process a document file into the vector store.
        Returns a status dict with chunk count.
        """
        try:
            documents = self._load_document(file_path)

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP,
            )
            chunks = splitter.split_documents(documents)

            if not chunks:
                return {"success": False, "error": "No text content found in document."}

            if self.vector_store is None:
                self.vector_store = FAISS.from_documents(chunks, self.embeddings)
            else:
                self.vector_store.add_documents(chunks)

            # Persist to disk
            os.makedirs(config.VECTOR_STORE_DIR, exist_ok=True)
            self.vector_store.save_local(config.VECTOR_STORE_DIR)
            self._build_qa_chain()

            return {
                "success": True,
                "chunks": len(chunks),
                "pages": len(documents),
                "filename": os.path.basename(file_path),
            }
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def query(self, question: str) -> dict:
        """
        Run a RAG query against the ingested documents.
        Returns answer and source metadata.
        """
        # LLM not available
        if self.llm is None:
            hint = (
                "WatsonX LLM is not connected. "
                f"Reason: {self.llm_error}. "
                "Please ensure your WatsonX project is associated with a Watson Machine Learning instance on IBM Cloud."
            )
            return {"success": False, "error": hint}

        if self.qa_chain is None:
            return {
                "success": False,
                "error": "No documents have been uploaded yet. Please upload a recipe document first.",
            }
        try:
            result = self.qa_chain.invoke({"query": question})
            sources = []
            for doc in result.get("source_documents", []):
                meta = doc.metadata
                sources.append({
                    "source": meta.get("source", "Unknown"),
                    "page": meta.get("page", "N/A"),
                    "preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                })
            return {
                "success": True,
                "answer": result["result"],
                "sources": sources,
            }
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def clear_store(self) -> dict:
        """Delete the vector store and reset state."""
        try:
            if os.path.exists(config.VECTOR_STORE_DIR):
                shutil.rmtree(config.VECTOR_STORE_DIR)
            if os.path.exists(config.UPLOAD_FOLDER):
                shutil.rmtree(config.UPLOAD_FOLDER)
            self.vector_store = None
            self.qa_chain = None
            return {"success": True, "message": "Vector store cleared."}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def get_stats(self) -> dict:
        """Return basic stats about the current vector store."""
        if self.vector_store is None:
            return {"documents_loaded": False, "total_vectors": 0}
        return {
            "documents_loaded": True,
            "total_vectors": self.vector_store.index.ntotal,
            "llm_connected": self.llm is not None,
            "llm_error": self.llm_error,
        }


# Singleton instance shared by Flask routes
rag_engine = RAGEngine()

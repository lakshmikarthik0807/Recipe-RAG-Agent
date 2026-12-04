# 🍽️ Recipe Document Q&A — RAG Agent

A production-ready **Retrieval-Augmented Generation (RAG)** application that lets you upload recipe documents and ask natural-language questions about them, powered by **IBM WatsonX AI**.

---

## 🏗️ Architecture

```
┌─────────────────┐        HTTP REST        ┌──────────────────────┐
│  Streamlit UI   │ ◄──────────────────────► │   Flask API (app.py)  │
│ (streamlit_app) │       :5000             │                      │
└─────────────────┘                         └──────────┬───────────┘
      :8501                                            │
                                                       ▼
                                            ┌──────────────────────┐
                                            │   RAG Engine         │
                                            │  (rag_engine.py)     │
                                            │                      │
                                            │  FAISS Vector Store  │
                                            │  + LangChain         │
                                            │  + WatsonX LLM       │
                                            └──────────────────────┘
```

---

## 📁 Project Structure

```
Karthik/
├── app.py                  # Flask REST API backend
├── streamlit_app.py        # Streamlit frontend UI
├── rag_engine.py           # RAG pipeline (ingest + query)
├── config.py               # Configuration & credentials
├── run.py                  # Launches Flask + Streamlit together
├── test_connection.py      # Verify WatsonX credentials
├── requirements.txt        # Python dependencies
├── config.env              # Environment variables
├── sample_recipes.txt      # Sample document to test with
├── uploads/                # Uploaded documents (auto-created)
└── vector_store/           # FAISS index (auto-created)
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `torch` and `sentence-transformers` will download the embedding model (~90 MB) on first run.

### 2. Verify WatsonX connection (optional but recommended)

```bash
python test_connection.py
```

### 3. Start the application

```bash
# Option A — start both services at once
python run.py

# Option B — start separately
# Terminal 1:
python app.py

# Terminal 2:
streamlit run streamlit_app.py
```

### 4. Open the UI

Navigate to **http://localhost:8501** in your browser.

---

## 🔑 Credentials

Configured in `config.env` and `config.py`:

| Variable | Value |
|---|---|
| `WATSONX_API_KEY` | `wn8aazSb_avPsuYosmW3q3S5PiTxBQ4v8wznKKAgrRyf` |
| `WATSONX_PROJECT_ID` | `5f605694-d57f-4972-bc01-25a021769160` |
| `WATSONX_URL` | `https://us-south.ml.cloud.ibm.com` |

---

## 📄 Supported Document Formats

| Format | Extension | Notes |
|---|---|---|
| PDF | `.pdf` | Multi-page supported |
| Plain text | `.txt` | UTF-8 encoding |
| Word document | `.docx` | Full text extraction |

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| POST | `/api/upload` | Upload a document (multipart form) |
| POST | `/api/query` | Ask a question (`{"question": "..."}`) |
| POST | `/api/clear` | Clear vector store |
| GET | `/api/stats` | Vector store statistics |

---

## 💡 Sample Usage

1. Upload `sample_recipes.txt` via the sidebar
2. Ask: *"How do I make pasta carbonara?"*
3. Ask: *"What are the ingredients for tiramisu?"*
4. Ask: *"Give me a quick vegetarian recipe"*

---

## ⚙️ Customisation

Edit `config.py` to change:
- `WATSONX_MODEL_ID` — swap to any WatsonX foundation model
- `CHUNK_SIZE` / `CHUNK_OVERLAP` — tune document splitting
- `TOP_K_RESULTS` — number of retrieved chunks per query
- `EMBEDDING_MODEL` — swap to a different sentence-transformer

"""
streamlit_app.py — Streamlit frontend for the Recipe RAG Agent
Run:  streamlit run streamlit_app.py
"""
import os
import time
import requests
import streamlit as st

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🍽️ Recipe RAG Agent",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "Recipe Document Q&A powered by IBM WatsonX AI",
    },
)

FLASK_BASE_URL = os.getenv("FLASK_BASE_URL", "http://localhost:5000")

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Header banner ── */
    .hero {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 16px;
        padding: 36px 40px;
        margin-bottom: 28px;
        text-align: center;
        color: white;
        box-shadow: 0 8px 32px rgba(15,52,96,0.4);
    }
    .hero h1 { font-size: 2.4rem; font-weight: 700; margin: 0 0 8px; }
    .hero p  { font-size: 1.05rem; opacity: 0.85; margin: 0; }

    /* ── Cards ── */
    .card {
        background: #ffffff;
        border: 1px solid #e8ecf0;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }

    /* ── Answer box ── */
    .answer-box {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        border-left: 4px solid #0ea5e9;
        border-radius: 0 12px 12px 0;
        padding: 20px 24px;
        margin: 16px 0;
        line-height: 1.8;
    }

    /* ── Source chip ── */
    .source-chip {
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.85rem;
        color: #475569;
    }

    /* ── Status badge ── */
    .badge-success { color: #15803d; background: #dcfce7; border-radius: 6px; padding: 2px 10px; font-size: 0.8rem; }
    .badge-warning { color: #92400e; background: #fef3c7; border-radius: 6px; padding: 2px 10px; font-size: 0.8rem; }
    .badge-error   { color: #991b1b; background: #fee2e2; border-radius: 6px; padding: 2px 10px; font-size: 0.8rem; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] { background: #0f172a !important; }
    section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    section[data-testid="stSidebar"] .stButton > button {
        background: #1e40af !important;
        color: white !important;
        border-radius: 8px !important;
        border: none !important;
        width: 100%;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: #1d4ed8 !important;
    }

    /* ── Chat bubbles ── */
    .msg-user {
        background: #1e40af;
        color: white;
        border-radius: 18px 18px 4px 18px;
        padding: 12px 18px;
        margin: 8px 0;
        max-width: 75%;
        margin-left: auto;
        font-size: 0.95rem;
    }
    .msg-bot {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 18px 18px 18px 4px;
        padding: 12px 18px;
        margin: 8px 0;
        max-width: 90%;
        font-size: 0.95rem;
        line-height: 1.7;
    }

    /* ── File uploader ── */
    [data-testid="stFileUploader"] {
        border: 2px dashed #94a3b8 !important;
        border-radius: 12px !important;
        padding: 16px !important;
    }

    /* ── Spinner ── */
    .stSpinner > div { border-top-color: #1e40af !important; }

    /* ── Metrics ── */
    [data-testid="metric-container"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Session state initialisation ──────────────────────────────────────────────
def init_session():
    defaults = {
        "chat_history": [],
        "docs_loaded": False,
        "total_vectors": 0,
        "uploaded_files": [],
        "processing": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session()


# ── Helper: call Flask API ────────────────────────────────────────────────────
def api_post(endpoint: str, **kwargs) -> dict:
    try:
        resp = requests.post(f"{FLASK_BASE_URL}{endpoint}", timeout=120, **kwargs)
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"success": False, "error": "Cannot connect to Flask backend. Is it running?"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def api_get(endpoint: str) -> dict:
    try:
        resp = requests.get(f"{FLASK_BASE_URL}{endpoint}", timeout=10)
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"success": False, "error": "Cannot connect to Flask backend. Is it running?"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def refresh_stats():
    stats = api_get("/api/stats")
    if "total_vectors" in stats:
        st.session_state.docs_loaded = stats.get("documents_loaded", False)
        st.session_state.total_vectors = stats.get("total_vectors", 0)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🍽️ Recipe RAG Agent")
    st.markdown("---")

    # Back-end status
    health = api_get("/")
    if "service" in health:
        st.markdown('<span class="badge-success">● Backend Online</span>', unsafe_allow_html=True)
        st.caption(f"Model: `{health.get('model', 'N/A')}`")
        # Show WatsonX LLM status
        stats_chk = api_get("/api/stats")
        if stats_chk.get("llm_connected") is False:
            st.markdown('<span class="badge-warning">⚠ WatsonX LLM not connected</span>', unsafe_allow_html=True)
            with st.expander("LLM error detail"):
                st.caption(stats_chk.get("llm_error", "Unknown error"))
        elif stats_chk.get("llm_connected"):
            st.markdown('<span class="badge-success">● WatsonX LLM connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-error">● Backend Offline</span>', unsafe_allow_html=True)
        st.warning(health.get("error", "Unknown error"))

    st.markdown("---")
    st.markdown("### 📄 Upload Documents")
    st.caption("Supported: PDF, TXT, DOCX")

    uploaded_files = st.file_uploader(
        "Drop recipe documents here",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        for uf in uploaded_files:
            if uf.name not in st.session_state.uploaded_files:
                with st.spinner(f"Processing {uf.name}…"):
                    result = api_post(
                        "/api/upload",
                        files={"file": (uf.name, uf.read(), uf.type)},
                    )
                if result.get("success"):
                    st.session_state.uploaded_files.append(uf.name)
                    st.success(
                        f"✅ {uf.name}\n"
                        f"Pages: {result.get('pages','?')} | Chunks: {result.get('chunks','?')}"
                    )
                    refresh_stats()
                else:
                    st.error(f"❌ {uf.name}: {result.get('error','Unknown error')}")

    st.markdown("---")
    st.markdown("### 📊 Knowledge Base")
    refresh_stats()
    col1, col2 = st.columns(2)
    with col1:
        status_text = "Loaded" if st.session_state.docs_loaded else "Empty"
        st.metric("Status", status_text)
    with col2:
        st.metric("Vectors", st.session_state.total_vectors)

    if st.session_state.uploaded_files:
        st.markdown("**Uploaded files:**")
        for fname in st.session_state.uploaded_files:
            st.markdown(f"• `{fname}`")

    st.markdown("---")
    if st.button("🗑️ Clear All Documents"):
        result = api_post("/api/clear")
        if result.get("success"):
            st.session_state.uploaded_files = []
            st.session_state.docs_loaded = False
            st.session_state.total_vectors = 0
            st.session_state.chat_history = []
            st.success("Knowledge base cleared!")
            st.rerun()
        else:
            st.error(result.get("error", "Failed to clear"))

    st.markdown("---")
    st.markdown("### 💡 Sample Questions")
    sample_questions = [
        "What recipes are in the document?",
        "How do I make pasta carbonara?",
        "List all vegetarian recipes",
        "What are the ingredients for the chocolate cake?",
        "Give me a quick 30-minute meal recipe",
    ]
    for q in sample_questions:
        if st.button(q, key=f"sq_{q[:20]}"):
            st.session_state.pending_question = q
            st.rerun()

    st.markdown("---")
    st.caption("Powered by IBM WatsonX AI")


# ── Main content ──────────────────────────────────────────────────────────────

# Hero banner
st.markdown(
    """
    <div class="hero">
      <h1>🍽️ Recipe Document Q&A — RAG Agent</h1>
      <p>Upload your recipe documents and ask anything about ingredients, cooking steps, and techniques.</p>
      <p style="font-size:0.85rem;opacity:0.6;margin-top:8px;">Powered by IBM WatsonX AI · LangChain · FAISS Vector Search</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top metrics row
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("📄 Documents", len(st.session_state.uploaded_files))
with m2:
    st.metric("🧠 Vectors", st.session_state.total_vectors)
with m3:
    st.metric("💬 Questions Asked", len([m for m in st.session_state.chat_history if m["role"] == "user"]))
with m4:
    kb_status = "✅ Ready" if st.session_state.docs_loaded else "⚠️ Upload a doc"
    st.metric("Knowledge Base", kb_status)

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_chat, tab_history, tab_about = st.tabs(["💬 Chat", "📜 History", "ℹ️ About"])

# ── TAB 1: Chat ───────────────────────────────────────────────────────────────
with tab_chat:
    if not st.session_state.docs_loaded:
        st.info("👈 Upload at least one recipe document in the sidebar to start asking questions.")

    # Display existing chat messages
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="msg-user">🧑‍🍳 {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            sources_html = ""
            if msg.get("sources"):
                sources_html = "<br><br><strong>📚 Sources:</strong><br>" + "".join(
                    f'<div class="source-chip">📄 {s["source"]} | Page {s["page"]}<br>'
                    f'<em>{s["preview"]}</em></div>'
                    for s in msg["sources"]
                )
            st.markdown(
                f'<div class="msg-bot">🤖 {msg["content"]}{sources_html}</div>',
                unsafe_allow_html=True,
            )

    # Input box + send
    with st.form("chat_form", clear_on_submit=True):
        q_col, btn_col = st.columns([5, 1])
        with q_col:
            user_input = st.text_input(
                "Ask about a recipe…",
                placeholder="e.g. How do I make a classic tiramisu?",
                label_visibility="collapsed",
                key="chat_input",
            )
        with btn_col:
            submitted = st.form_submit_button("Send 🚀", use_container_width=True)

    # Handle pending question from sidebar sample buttons
    if "pending_question" in st.session_state:
        user_input = st.session_state.pop("pending_question")
        submitted = True

    if submitted and user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("🤔 Thinking…"):
            result = api_post("/api/query", json={"question": user_input})

        if result.get("success"):
            answer = result.get("answer", "No answer returned.")
            sources = result.get("sources", [])
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })
        else:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": f"❌ Error: {result.get('error', 'Unknown error')}",
                "sources": [],
            })
        st.rerun()

    # Clear chat button
    if st.session_state.chat_history:
        if st.button("🧹 Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()


# ── TAB 2: History ────────────────────────────────────────────────────────────
with tab_history:
    st.markdown("### 📜 Conversation History")
    if not st.session_state.chat_history:
        st.info("No conversation history yet. Start chatting!")
    else:
        for i, msg in enumerate(st.session_state.chat_history):
            role_label = "🧑‍🍳 You" if msg["role"] == "user" else "🤖 Agent"
            with st.expander(f"{role_label}: {msg['content'][:80]}…", expanded=False):
                st.write(msg["content"])
                if msg.get("sources"):
                    st.markdown("**Sources:**")
                    for s in msg["sources"]:
                        st.markdown(
                            f"- 📄 **{s['source']}** (Page {s['page']})\n  > {s['preview']}"
                        )


# ── TAB 3: About ──────────────────────────────────────────────────────────────
with tab_about:
    st.markdown(
        """
        <div class="card">
          <h3>🍽️ Recipe Document Q&A — RAG Agent</h3>
          <p>This application uses a <strong>Retrieval-Augmented Generation (RAG)</strong> pipeline to answer questions
          about your uploaded recipe documents using <strong>IBM WatsonX AI</strong>.</p>

          <h4>🏗️ Architecture</h4>
          <ul>
            <li><strong>Frontend</strong>: Streamlit</li>
            <li><strong>Backend API</strong>: Flask (REST)</li>
            <li><strong>LLM</strong>: IBM WatsonX (Granite 13B Instruct)</li>
            <li><strong>Embeddings</strong>: Sentence Transformers (all-MiniLM-L6-v2)</li>
            <li><strong>Vector Store</strong>: FAISS (local)</li>
            <li><strong>Framework</strong>: LangChain</li>
          </ul>

          <h4>📄 Supported Document Formats</h4>
          <ul>
            <li>PDF (.pdf)</li>
            <li>Plain Text (.txt)</li>
            <li>Word Documents (.docx)</li>
          </ul>

          <h4>🔄 How It Works</h4>
          <ol>
            <li>Upload recipe documents via the sidebar.</li>
            <li>Documents are chunked and embedded into a FAISS vector index.</li>
            <li>When you ask a question, the top relevant chunks are retrieved.</li>
            <li>WatsonX LLM generates an answer grounded in those chunks.</li>
          </ol>

          <h4>⚙️ Configuration</h4>
          <table>
            <tr><td><strong>WatsonX URL</strong></td><td>https://us-south.ml.cloud.ibm.com</td></tr>
            <tr><td><strong>Model</strong></td><td>ibm/granite-13b-instruct-v2</td></tr>
            <tr><td><strong>Chunk Size</strong></td><td>500 tokens</td></tr>
            <tr><td><strong>Top-K Retrieval</strong></td><td>5 chunks</td></tr>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

"""
app.py — Flask REST API backend for the Recipe RAG Agent
"""
import os
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

import config
from rag_engine import rag_engine

# ── Flask setup ───────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = config.FLASK_SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024   # 50 MB limit

os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)
os.makedirs(config.VECTOR_STORE_DIR, exist_ok=True)


def allowed_file(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in config.ALLOWED_EXTENSIONS
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def health():
    """Health-check / root endpoint."""
    return jsonify({
        "status": "online",
        "service": "Recipe RAG Agent",
        "model": config.WATSONX_MODEL_ID,
    })


@app.route("/api/upload", methods=["POST"])
def upload_document():
    """
    Upload a recipe document (PDF / TXT / DOCX).
    Ingests the document into the FAISS vector store.
    """
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part in request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": f"Unsupported file type. Allowed: {', '.join(config.ALLOWED_EXTENSIONS)}",
        }), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(config.UPLOAD_FOLDER, filename)
    file.save(save_path)

    result = rag_engine.ingest_document(save_path)
    status_code = 200 if result["success"] else 500
    return jsonify(result), status_code


@app.route("/api/query", methods=["POST"])
def query_documents():
    """
    POST { "question": "<user question>" }
    Returns the LLM answer plus retrieved source snippets.
    """
    data = request.get_json(silent=True)
    if not data or "question" not in data:
        return jsonify({"success": False, "error": "Missing 'question' in request body"}), 400

    question = data["question"].strip()
    if not question:
        return jsonify({"success": False, "error": "Question cannot be empty"}), 400

    result = rag_engine.query(question)
    status_code = 200 if result["success"] else 500
    return jsonify(result), status_code


@app.route("/api/clear", methods=["POST"])
def clear_store():
    """Remove all uploaded documents and reset the vector store."""
    result = rag_engine.clear_store()
    status_code = 200 if result["success"] else 500
    return jsonify(result), status_code


@app.route("/api/stats", methods=["GET"])
def get_stats():
    """Return vector store statistics."""
    return jsonify(rag_engine.get_stats())


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Recipe RAG Agent — Flask API")
    print(f"  WatsonX URL   : {config.WATSONX_URL}")
    print(f"  Model         : {config.WATSONX_MODEL_ID}")
    print(f"  Listening on  : http://localhost:{config.FLASK_PORT}")
    print("=" * 60)
    app.run(
        host="0.0.0.0",
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
    )

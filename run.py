"""
run.py — Convenience launcher: starts Flask + Streamlit in parallel
Usage:   python run.py
"""
import subprocess
import sys
import os
import time
import threading


def run_flask():
    subprocess.run(
        [sys.executable, "app.py"],
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )


def run_streamlit():
    time.sleep(2)   # give Flask a head start
    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port", "8501",
            "--server.headless", "false",
            "--theme.base", "light",
        ],
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )


if __name__ == "__main__":
    print("=" * 60)
    print("  🍽️  Recipe RAG Agent — Starting services")
    print("  Flask  → http://localhost:5000")
    print("  Streamlit → http://localhost:8501")
    print("  Press Ctrl+C to stop both.")
    print("=" * 60)

    flask_thread     = threading.Thread(target=run_flask,     daemon=True)
    streamlit_thread = threading.Thread(target=run_streamlit, daemon=True)

    flask_thread.start()
    streamlit_thread.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n👋 Shutting down…")

"""
test_connection.py — Verify WatsonX credentials before running the full app
"""
from ibm_watsonx_ai import APIClient, Credentials
import config

def test_watsonx_connection():
    print("Testing WatsonX connection…")
    print(f"  URL        : {config.WATSONX_URL}")
    print(f"  Project ID : {config.WATSONX_PROJECT_ID}")
    print(f"  API Key    : {config.WATSONX_API_KEY[:8]}…")
    try:
        creds = Credentials(url=config.WATSONX_URL, api_key=config.WATSONX_API_KEY)
        client = APIClient(credentials=creds, project_id=config.WATSONX_PROJECT_ID)
        models = client.foundation_models.TextModels
        print(f"  ✅ Connected! Available models retrieved successfully.")
        return True
    except Exception as e:
        print(f"  ❌ Connection failed: {e}")
        return False


def test_embeddings():
    print("\nTesting embedding model…")
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        emb = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
        vec = emb.embed_query("test recipe query")
        print(f"  ✅ Embeddings working! Vector dim: {len(vec)}")
        return True
    except Exception as e:
        print(f"  ❌ Embedding test failed: {e}")
        return False


if __name__ == "__main__":
    ok1 = test_watsonx_connection()
    ok2 = test_embeddings()
    if ok1 and ok2:
        print("\n🎉 All checks passed! You can now run: python run.py")
    else:
        print("\n⚠️  Some checks failed. Review the errors above.")

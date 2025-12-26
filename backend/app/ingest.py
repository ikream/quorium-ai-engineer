"""
Standalone script to ingest documents into the RAG system.
Usage: python -m app.ingest
"""
import glob
import os
import sys
from dotenv import load_dotenv

# -------- LOAD ENV VARIABLES --------
load_dotenv()  # <- charge le .env
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not HUGGINGFACEHUB_API_TOKEN:
    raise ValueError("❌ HUGGINGFACEHUB_API_TOKEN not found in environment. Please set it in your .env file.")

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.rag import RAGSystem

def main():
    print("=" * 60)
    print("🚀 RAG Document Ingestion Script")
    print("=" * 60)

    # Initialize RAG system
    rag = RAGSystem()  # HuggingFaceHub pourra lire le token depuis l'environnement

    # Find documents
    data_dir = "./data"
    if not os.path.exists(data_dir):
        print(f"❌ Data directory not found: {data_dir}")
        print("Creating data directory...")
        os.makedirs(data_dir)
        print("✅ Please add PDF or TXT files to ./data/ and run again")
        return

    pdf_files = glob.glob(os.path.join(data_dir, "*.pdf"))
    txt_files = glob.glob(os.path.join(data_dir, "*.txt"))
    all_files = pdf_files + txt_files

    if not all_files:
        print(f"❌ No documents found in {data_dir}")
        print("Please add PDF or TXT files to the data directory")
        return

    print(f"\n📚 Found {len(all_files)} documents:")
    for f in all_files:
        print(f"  • {os.path.basename(f)}")

    print("\n🔄 Starting ingestion...")
    try:
        rag.ingest_documents(all_files)
        print("\n" + "=" * 60)
        print("✅ Ingestion completed successfully!")
        print("=" * 60)
    except Exception as e:
        print(f"\n❌ Error during ingestion: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

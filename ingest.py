from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
import os
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# --- Configuration ---
DATA_PATH = "./data"  # Current working directory
DB_PATH = "./ChromaDB"  # Directory for persistent storage
# I've interpreted "disc" as a generic file extension to attempt to load
FILE_GLOBS = ["*.docx", "*.md", "*.pdf", "*.disc"]


def load_documents():
    documents = []
    for glob_pattern in FILE_GLOBS:
        print(f"Loading {glob_pattern}...")
        if FILE_GLOBS==["*.docx"]:
            # documents.extend(DirectoryLoader().load_documents(glob_pattern))
            loader = DirectoryLoader(
                './data',
                glob="**/*.pdf",
                loader_cls=PyPDFLoader
            )
            documents = loader.load()
        else:
            try:
                # UnstructuredLoader handles various formats effectively
                loader = DirectoryLoader(
                    DATA_PATH,
                    glob=glob_pattern,
                    loader_cls=UnstructuredFileLoader,
                    show_progress=True,
                    use_multithreading=True
                )
                loaded_docs = loader.load()
                documents.extend(loaded_docs)
                print(f"Found {len(loaded_docs)} files for {glob_pattern}")
            except Exception as e:
                print(f"Error loading {glob_pattern}: {e}")

    return documents


def create_or_update_db():
    # 1. Load Data
    raw_documents = load_documents()
    if not raw_documents:
        print("No documents found to ingest.")
        return

    # 2. Chunk Data
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(raw_documents)
    print(f"Split {len(raw_documents)} documents into {len(chunks)} chunks.")

    # 3. Initialize Embedding Model
    # Corrected model name from 'mbai-embedded-larger' to 'mxbai-embed-large'
    embedding_model = OllamaEmbeddings(model="mxbai-embed-large")

    # 4. Store in ChromaDB (Persistent)
    # If directory exists, it loads it. If not, it creates it.
    print("Updating ChromaDB...")
    vector_db = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embedding_model,
        collection_name="local_rag_collection"
    )

    # This adds the new chunks to the existing DB
    vector_db.add_documents(documents=chunks)
    print(f"Successfully saved to {DB_PATH}")


if __name__ == "__main__":
    create_or_update_db()
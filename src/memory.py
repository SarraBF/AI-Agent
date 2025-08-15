import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# Folder to store FAISS index
INDEX_PATH = os.path.join(os.path.dirname(__file__), "../storage/faiss_index")

def get_vector_store():
    embeddings = OpenAIEmbeddings()

    if os.path.exists(INDEX_PATH):
        return FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    else:
        texts = []  # You can load initial data here if needed

        if not texts:
            print("[WARNING] No texts found for FAISS index. Creating empty index.")
            # Create a dummy FAISS index to avoid errors
            return FAISS.from_texts(["placeholder text"], embeddings)

        return FAISS.from_texts(texts, embeddings)

def save_vector_store(store):
    os.makedirs(INDEX_PATH, exist_ok=True)
    store.save_local(INDEX_PATH)

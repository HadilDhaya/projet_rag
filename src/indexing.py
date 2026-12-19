"""Étape 4 du pipeline : embeddings et stockage dans ChromaDB."""
from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from chunking import create_chunks
from loader import load_documents
from preprocessing import preprocess_documents

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION_NAME = "corpus_cybersecurite"


@lru_cache(maxsize=1)
def get_model():
    """Charge le modèle d'embedding une seule fois."""
    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts):
    """Transforme une liste de textes en vecteurs normalisés."""
    return get_model().encode(list(texts), normalize_embeddings=True).tolist()


def build_index(chunks):
    """Recrée la collection ChromaDB et y stocke les chunks et leurs vecteurs."""
    client = chromadb.PersistentClient(path=str(DB_DIR))
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    texts = [c["text"] for c in chunks]
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embed_texts(texts),
        metadatas=[c["metadata"] for c in chunks],
    )
    return collection


def get_collection():
    """Ouvre la collection déjà indexée."""
    return chromadb.PersistentClient(path=str(DB_DIR)).get_collection(COLLECTION_NAME)


def print_index_report(chunks, collection):
    """Vérifie que chaque chunk possède bien son vecteur."""
    sample = collection.get(limit=1, include=["embeddings"])
    limit = get_model().max_seq_length
    lengths = [len(get_model().tokenizer(c["text"])["input_ids"]) for c in chunks]
    print(f"Modèle d'embedding : {MODEL_NAME}")
    print(f"Chunks à indexer   : {len(chunks)}")
    print(f"Vecteurs indexés   : {collection.count()}")
    print(f"Dimension          : {len(sample['embeddings'][0])}")
    print("Vector store       : ChromaDB (index HNSW, distance cosinus)")
    print(f"Chunks au-delà de {limit} tokens : {sum(n > limit for n in lengths)}")


if __name__ == "__main__":
    chunks = create_chunks(preprocess_documents(load_documents()))
    collection = build_index(chunks)
    print_index_report(chunks, collection)
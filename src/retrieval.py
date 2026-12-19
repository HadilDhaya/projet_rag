"""Étape 5 du pipeline : recherche des chunks les plus proches de la question."""
import sys

from indexing import embed_texts, get_collection

TOP_K = 5


def retrieve(question, top_k=TOP_K):
    """Vectorise la question et retourne les Top-k chunks, du plus proche au moins proche."""
    results = get_collection().query(
        query_embeddings=embed_texts([question]),
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "id": chunk_id,
            "text": text,
            "source": metadata["source"],
            "page": metadata["page"],
            "score": round(1 - distance, 3),  # similarité cosinus
        }
        for chunk_id, text, metadata, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]


def print_results(question, chunks, width=110):
    """Affiche les chunks récupérés avec leur score et leur source."""
    print(f"\nQuestion : {question}")
    for rank, chunk in enumerate(chunks, start=1):
        preview = " ".join(chunk["text"].split())[:width]
        print(f"  {rank}. [{chunk['score']:.3f}] {chunk['source']}, p. {chunk['page']}")
        print(f"     {preview}...")


TEST_QUESTIONS = [
    "Qu'est-ce qu'un rançongiciel ?",
    "Que faire si je suis victime d'hameçonnage ?",
    "Comment choisir un mot de passe robuste ?",
    "Pourquoi faut-il faire des sauvegardes ?",
    "Quel est le prix d'un abonnement antivirus ?",
    "Quelle est la capitale de l'Australie ?",
]

if __name__ == "__main__":
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else TEST_QUESTIONS
    for question in questions:
        print_results(question, retrieve(question))
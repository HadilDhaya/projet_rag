"""Étape 3 du pipeline : découpage en chunks et métadonnées."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from loader import load_documents
from preprocessing import preprocess_documents

CHUNK_SIZE = 500      # en caractères
CHUNK_OVERLAP = 80    # en caractères
MIN_CHARS = 40        # en dessous, le morceau n'apporte pas d'information


def create_chunks(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Découpe chaque page et associe ses métadonnées à chaque chunk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # paragraphe, puis ligne, puis fin de phrase, puis mot
        separators=[r"\n\n", r"\n", r"(?<=[.!?]) ", r" ", r""],
        is_separator_regex=True,
    )
    chunks = []
    for page in pages:
        texts = [t for t in splitter.split_text(page["text"]) if len(t) >= MIN_CHARS]
        for index, text in enumerate(texts, start=1):
            stem = page["source"].removesuffix(".pdf")
            chunks.append({
                "id": f"{stem}_p{page['page']}_c{index}",
                "text": text,
                "metadata": {
                    "source": page["source"],
                    "page": page["page"],
                    "chunk_index": index,
                },
            })
    return chunks


def print_chunks(chunks, examples=2):
    """Affiche les paramètres, le nombre de chunks et quelques exemples."""
    sizes = [len(c["text"]) for c in chunks]
    print(f"chunk_size = {CHUNK_SIZE} | chunk_overlap = {CHUNK_OVERLAP} | unité : caractères")
    print(f"Nombre total de chunks : {len(chunks)}")
    print(f"Taille min / moyenne / max : {min(sizes)} / {sum(sizes) // len(sizes)} / {max(sizes)}")
    for source in sorted({c["metadata"]["source"] for c in chunks}):
        count = sum(c["metadata"]["source"] == source for c in chunks)
        print(f"  - {source} : {count} chunks")
    middle = len(chunks) // 2
    for chunk in chunks[middle:middle + examples]:
        print(f"\n--- {chunk['id']} ---")
        print(f"Métadonnées : {chunk['metadata']}")
        print(chunk["text"])


if __name__ == "__main__":
    print_chunks(create_chunks(preprocess_documents(load_documents())))
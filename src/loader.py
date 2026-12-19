"""Étape 1 du pipeline : chargement des documents."""
from pathlib import Path

import pymupdf

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"


def load_documents(corpus_dir=CORPUS_DIR):
    """Retourne une liste de pages : {source, page, text}."""
    pages = []
    for path in sorted(Path(corpus_dir).glob("*.pdf")):
        with pymupdf.open(path) as doc:
            for number, page in enumerate(doc, start=1):
                pages.append({
                    "source": path.name,
                    "page": number,
                    "text": page.get_text("text"),
                })
    return pages


def print_summary(pages):
    """Affiche la liste des documents chargés."""
    print(f"{'Document':<30}{'Pages':>6}{'Caractères':>12}{'Pages vides':>13}")
    for source in sorted({p["source"] for p in pages}):
        doc = [p for p in pages if p["source"] == source]
        chars = sum(len(p["text"]) for p in doc)
        empty = sum(1 for p in doc if len(p["text"].strip()) < 50)
        print(f"{source:<30}{len(doc):>6}{chars:>12}{empty:>13}")
    print(f"\nTotal : {len(pages)} pages")


if __name__ == "__main__":
    print_summary(load_documents()) 
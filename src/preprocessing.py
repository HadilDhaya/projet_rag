"""Étape 2 du pipeline : nettoyage du texte extrait."""
import re
import unicodedata

from loader import load_documents

# Mots composés dont le tiret doit rester quand ils sont coupés en fin de ligne
KEEP_HYPHEN = {"peut", "celui", "celle", "ceux", "vous", "lui", "elle",
               "c'est", "phishing", "sous", "non", "mot"}

# Mots qui finissent réellement par "fi" ou "ff" : ne pas les recoller
REAL_WORDS = {"défi", "wifi", "wi-fi", "staff"}

# Noms dont les majuscules internes sont normales
KEEP_CASE = {"DDoS", "SaaS", "PaaS", "IaaS", "ExpertCyber", "WannaCry",
             "OneDrive", "LinkedIn", "WhatsApp", "YouTube", "GitHub"}


def remove_vertical_text(text, max_len=3, min_run=4):
    """Supprime les titres verticaux, extraits en suites de lignes très courtes."""
    kept, run = [], []
    for line in text.split("\n") + [None]:
        if line is not None and len(line.strip()) <= max_len:
            run.append(line)
            continue
        if sum(1 for item in run if item.strip()) < min_run:
            kept.extend(run)
        run = []
        if line is not None:
            kept.append(line)
    return "\n".join(kept)


def fix_hyphenation(text):
    """Recolle les mots coupés en fin de ligne : 'pro-' + 'cessus'."""
    def join(match):
        left, right = match.groups()
        hyphen = "-" if left.lower() in KEEP_HYPHEN else ""
        return left + hyphen + right
    return re.sub(r"([\w']+)-[ \t]*\n[ \t]*([a-zà-ÿ]\w*)", join, text)


def fix_ligatures(text):
    """Recolle les mots cassés après une ligature : 'fi chiers', 'chiff rant'."""
    def join(match):
        word = match.group(1)
        return match.group(0) if word.lower() in REAL_WORDS else word
    return re.sub(r"(?<![\w-])([\w-]*(?:fi|fl|ff)) (?=[a-zà-ÿ])", join, text)


def fix_mixed_case(text):
    """Corrige les majuscules parasites des titres : 'victiMe' -> 'victime'."""
    def lower(match):
        word = match.group(0)
        mixed = re.search(r"[a-zà-ÿ][A-ZÀ-Ý]", word)
        return word.lower() if mixed and word not in KEEP_CASE else word
    return re.sub(r"[^\W\d_]{4,}", lower, text)


def clean_text(text):
    """Applique tous les traitements au texte d'une page."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "").replace("’", "'")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f\ufffd]", "", text)
    text = remove_vertical_text(text)
    text = re.sub(r"https?://\S+", "", text)
    text = fix_mixed_case(text)
    text = fix_hyphenation(text)
    text = re.sub(r"(?<![.!?:;\n])[ \t]*\n[ \t]*(?=[a-zà-ÿ])", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = fix_ligatures(text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def preprocess_documents(pages):
    """Nettoie chaque page en conservant la source et le numéro de page."""
    cleaned = [{**page, "text": clean_text(page["text"])} for page in pages]
    return [page for page in cleaned if page["text"]]


def print_report(raw, cleaned):
    """Compare les pages avant et après nettoyage."""
    before = "\n".join(p["text"] for p in raw)
    after = "\n".join(p["text"] for p in cleaned)
    checks = {
        "Caractères": len,
        "Lignes de 1 à 3 caractères": lambda t: sum(0 < len(l.strip()) <= 3 for l in t.split("\n")),
        "Mots coupés en fin de ligne": lambda t: len(re.findall(r"\w-[ \t]*\n[ \t]*[a-zà-ÿ]", t)),
        "URL": lambda t: len(re.findall(r"https?://", t)),
        "Ligatures cassées (ex. fi che)": lambda t: len(re.findall(r"\b\w*(?:fi|fl|ff) [a-zà-ÿ]{2,}", t)),
    }
    print(f"{'Contrôle':<34}{'Avant':>8}{'Après':>8}")
    for name, check in checks.items():
        print(f"{name:<34}{check(before):>8}{check(after):>8}")


if __name__ == "__main__":
    raw = load_documents()
    cleaned = preprocess_documents(raw)
    print_report(raw, cleaned)
    example = next(i for i, p in enumerate(raw) if "rancongiciels" in p["source"])
    key = (raw[example]["source"], raw[example]["page"])
    after = next(p for p in cleaned if (p["source"], p["page"]) == key)
    print(f"\n=== AVANT : {key[0]}, page {key[1]} ===\n{raw[example]['text'][:700]}")
    print(f"\n=== APRÈS : {key[0]}, page {key[1]} ===\n{after['text'][:700]}")
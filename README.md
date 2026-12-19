# Assistant documentaire en cybersécurité (RAG)

Application de question-réponse sur 3 documents publics de cybersécurité.
Chaque réponse cite ses sources (document et page du PDF).

## Pipeline

| Étape | Fichier | Fonction |
|---|---|---|
| Loading et parsing | `src/loader.py` | `load_documents()` |
| Preprocessing | `src/preprocessing.py` | `preprocess_documents()`, `clean_text()` |
| Chunking et métadonnées | `src/chunking.py` | `create_chunks()` |
| Embeddings et indexation | `src/indexing.py` | `embed_texts()`, `build_index()` |
| Retrieval | `src/retrieval.py` | `retrieve()` |
| Augmentation et génération | `src/generation.py` | `build_prompt()`, `call_llm()`, `answer_question()` |
| Interface | `app.py` | `prepare_index()`, `show_result()` |

## Choix techniques

| Élément | Choix |
|---|---|
| Parsing | PyMuPDF, page par page |
| Chunking | `RecursiveCharacterTextSplitter`, 500 caractères, overlap 80 |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2`, dimension 384 |
| Vector store | ChromaDB (HNSW, distance cosinus), 194 vecteurs |
| Retrieval | Top-k = 5, seuil de similarité 0,30 |
| LLM | `openai/gpt-oss-20b` via Groq |

## Corpus

| Fichier | Pages | Source |
|---|---|---|
| `anssi_guide_tpe_pme.pdf` | 19 | https://draaf.grand-est.agriculture.gouv.fr/IMG/pdf/20221001_anssi-guide-tpe_pme-2.pdf |
| `fiche_hameconnage.pdf` | 2 | https://www.cybermalveillance.gouv.fr/medias/2026/02/260129_FicheReflexe_Hameconnage.pdf |
| `fiche_rancongiciels.pdf` | 2 | https://www.eset.com/fileadmin/ESET/FR/Docs/cybermalveillance/FP_Rancongiciels.pdf |

Documents de l'ANSSI et de Cybermalveillance.gouv.fr, sous Licence Ouverte (Etalab).

## Installation (Windows, Python 3.11)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

Ajouter ensuite une clé Groq (https://console.groq.com/keys) dans `.env`.

## Lancement

```powershell
python src/indexing.py
python -m streamlit run app.py
```

Le premier lancement télécharge le modèle d'embedding.

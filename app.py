"""Étape 6 : interface Streamlit de l'assistant documentaire."""
import sys
from collections import Counter
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from chunking import create_chunks
from generation import LLM_MODEL, answer_question
from indexing import build_index, get_collection
from loader import load_documents
from preprocessing import preprocess_documents

st.set_page_config(page_title="Assistant cybersécurité", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Préparation de l'index...")
def prepare_index():
    """Ouvre l'index existant, ou le crée au premier lancement."""
    pages = load_documents()
    try:
        count = get_collection().count()
    except Exception:
        count = 0
    if count == 0:
        count = build_index(create_chunks(preprocess_documents(pages))).count()
    return Counter(page["source"] for page in pages), count


def show_result(result, diagnostic):
    """Affiche la réponse, ses sources et, si demandé, les chunks récupérés."""
    st.markdown(result["answer"])
    if result["sources"]:
        st.markdown("**Sources**")
        for item in result["sources"]:
            st.markdown(f"- [{item['number']}] `{item['source']}`, page {item['page']}")
    else:
        st.caption("Aucune source utilisée.")
    if diagnostic:
        with st.expander(f"Diagnostic : {len(result['chunks'])} chunks récupérés", expanded=True):
            for rank, chunk in enumerate(result["chunks"], start=1):
                st.markdown(
                    f"**[{rank}] {chunk['source']}, page {chunk['page']}** "
                    f"(similarité : {chunk['score']:.3f})"
                )
                st.text(chunk["text"])


documents, vector_count = prepare_index()
st.session_state.setdefault("history", [])

with st.sidebar:
    st.header("Corpus")
    for name, page_count in documents.items():
        st.markdown(f"- `{name}` : {page_count} pages")
    st.caption(f"{vector_count} vecteurs indexés | LLM : {LLM_MODEL}")
    top_k = st.slider("Top-k", 1, 10, 5)
    diagnostic = st.toggle("Mode diagnostic")
    if st.button("Effacer l'historique"):
        st.session_state.history = []

st.title("Assistant documentaire en cybersécurité")
st.caption("Les réponses proviennent uniquement des documents du corpus.")

for entry in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        show_result(entry["result"], diagnostic)

if question := st.chat_input("Posez votre question"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche dans le corpus..."):
                result = answer_question(question, top_k)
        except Exception as error:
            st.error(f"La réponse n'a pas pu être générée : {error}")
        else:
            show_result(result, diagnostic)
            st.session_state.history.append({"question": question, "result": result})
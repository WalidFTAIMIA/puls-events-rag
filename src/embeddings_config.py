"""
Configuration centrale des embeddings (Mistral).

Tous les scripts utilisent ce fichier pour être sûrs d'utiliser
le même modèle que celui qui a construit l'index FAISS.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

EMBEDDING_MODEL = "mistral-embed"   # 1024 dimensions

load_dotenv(PROJECT_ROOT / ".env")


def get_embeddings():
    api_key = os.getenv("MISTRAL_API_KEY")

    if not api_key:
        raise RuntimeError("MISTRAL_API_KEY introuvable dans le fichier .env")

    return MistralAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key,
    )
from pathlib import Path
import unicodedata

import pandas as pd

from langchain_core.documents import Document

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_community.vectorstores import FAISS

from langchain_huggingface import HuggingFaceEmbeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "events_filtered.csv"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

# Doit être le même modèle que dans src/chatbot.py
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# --------------------------------------------------
# Fonctions utilitaires
# --------------------------------------------------

MOIS = [
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
]


def clean_value(value):
    """
    Remplace les NaN par une chaîne vide.
    """

    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize(text):
    """
    Minuscules, sans accents, tirets et apostrophes remplacés par des espaces.
    Exemple : 'La Celle-Saint-Cloud' -> 'la celle saint cloud'
    """

    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("-", " ").replace("'", " ").replace("’", " ")

    return " ".join(text.split())


def parse_date(value):
    """
    Convertit la date en heure de Paris (ou None si invalide).
    """

    date = pd.to_datetime(value, utc=True, errors="coerce")

    if pd.isna(date):
        return None

    return date.tz_convert("Europe/Paris")


def format_date_fr(date):
    """
    Exemple : '19 décembre 2025 à 19h00'
    """

    if date is None:
        return ""

    return (
        f"{date.day} {MOIS[date.month - 1]} {date.year} "
        f"à {date.hour}h{date.minute:02d}"
    )


def format_lieu(row):
    """
    Combine le nom du lieu et l'adresse si disponibles.
    """

    parts = [
        clean_value(row.get("location_name", "")),
        clean_value(row.get("location_address", "")),
    ]

    return ", ".join(part for part in parts if part)


# --------------------------------------------------
# Chargement des données
# --------------------------------------------------

print("Chargement des données...")

df = pd.read_csv(INPUT_FILE)

print(f"{len(df)} événements chargés")


# --------------------------------------------------
# Création des documents LangChain
# --------------------------------------------------

documents = []

for _, row in df.iterrows():

    titre = clean_value(row.get("title_fr"))
    ville = clean_value(row.get("location_city", ""))
    lieu = format_lieu(row)
    date = parse_date(row.get("firstdate_begin"))
    date_fr = format_date_fr(date)
    categorie = clean_value(row.get("category", "")) or "Non renseignée"

    content = f"""
Titre :
{titre}

Description :
{clean_value(row.get('description_fr'))}

Mots clés :
{clean_value(row.get('keywords_fr', ''))}

Ville :
{ville}

Lieu :
{lieu}

Catégorie :
{categorie}

Date :
{date_fr}
"""

    metadata = {
        "uid": clean_value(row.get("uid")),
        "title": titre,
        "title_norm": normalize(titre),
        "city": ville,
        "city_norm": normalize(ville),
        "location": lieu,
        "region": clean_value(row.get("location_region")),
        "category": categorie,
        "date": date_fr,
        "day": date.day if date is not None else 0,
        "month": date.month if date is not None else 0,
        "year": date.year if date is not None else 0,
    }

    documents.append(
        Document(
            page_content=content.strip(),
            metadata=metadata
        )
    )

print(f"{len(documents)} documents créés")


# --------------------------------------------------
# Chunking
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print(f"{len(chunks)} chunks générés")


# --------------------------------------------------
# Embeddings
# --------------------------------------------------

print("Chargement du modèle d'embeddings...")

embeddings_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

print("Génération des embeddings...")


# --------------------------------------------------
# Construction FAISS
# --------------------------------------------------

vectorstore = FAISS.from_documents(
    chunks,
    embeddings_model
)

print("Index FAISS créé")


# --------------------------------------------------
# Sauvegarde
# --------------------------------------------------

VECTORSTORE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

vectorstore.save_local(
    str(VECTORSTORE_DIR)
)

print(f"Index sauvegardé dans : {VECTORSTORE_DIR}")
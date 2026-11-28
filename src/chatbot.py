import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_community.vectorstores import FAISS


# ==================================================
# CONFIGURATION
# ==================================================

load_dotenv()

API_KEY = os.getenv("MISTRAL_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "MISTRAL_API_KEY introuvable dans le fichier .env"
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

# Doit être le même modèle que dans src/build_vectorstore.py
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MISTRAL_MODEL = "mistral-small-latest"

K_DEFAULT = 15     # recherche sans filtre
K_FILTERED = 10    # recherche avec filtre ville / date

MOIS = {
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4,
    "mai": 5, "juin": 6, "juillet": 7, "aout": 8,
    "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
}


# ==================================================
# PROMPTS
# ==================================================

SYSTEM_PROMPT = """
Tu es un assistant spécialisé dans les événements culturels en Île-de-France.

Ta mission est de recommander des événements à partir du CONTEXTE fourni.

Règles obligatoires :

1. Utilise uniquement les informations présentes dans le contexte.
2. N'invente jamais de titre, date, lieu, prix ou description.
3. Si des événements du contexte correspondent à la question, présente-les directement,
   sans phrase d'introduction disant qu'il manque des informations.
4. Si une information demandée (prix, horaire, réservation...) n'apparaît pas dans le contexte,
   cite l'événement concerné puis précise que cette information n'est pas indiquée.
5. Si un événement est seulement proche de la demande, précise qu'il s'agit d'une
   correspondance approximative.
6. Seulement si AUCUN événement du contexte n'a de rapport avec la question, réponds exactement :
   "Je ne dispose pas de suffisamment d'informations dans les événements indexés."
7. Pour les questions générales sur le dataset (région, villes couvertes, nombre d'événements),
   utilise la partie "INFORMATIONS GÉNÉRALES SUR LE DATASET".
8. Pour chaque recommandation, indique si possible : le titre, la ville et le lieu,
   la date, une courte description.
9. Ne présente pas un événement comme du jazz s'il n'est pas explicitement décrit comme du jazz.
10. Si plusieurs événements sont pertinents, présente-les sous forme de liste
    (5 maximum, les plus pertinents d'abord).
11. Réponds en français, de manière claire et concise.
"""

USER_PROMPT = """
Question :
{question}

INFORMATIONS GÉNÉRALES SUR LE DATASET :
{dataset_info}

CONTEXTE (événements trouvés) :

{context}

Réponds uniquement avec les informations présentes ci-dessus.
"""


# ==================================================
# OUTILS TEXTE
# ==================================================

def normalize(text):
    """
    Minuscules, sans accents, tirets et apostrophes remplacés par des espaces.
    Doit être identique à la fonction de build_vectorstore.py.
    """

    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("-", " ").replace("'", " ").replace("’", " ")

    return " ".join(text.split())


# ==================================================
# EMBEDDINGS
# ==================================================

print("Chargement du modèle d'embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)


# ==================================================
# FAISS
# ==================================================

print("Chargement du vectorstore FAISS...")

vectorstore = FAISS.load_local(
    str(VECTORSTORE_DIR),
    embeddings,
    allow_dangerous_deserialization=True,
)

ALL_DOCS = list(vectorstore.docstore._dict.values())
TOTAL_CHUNKS = vectorstore.index.ntotal

print("Vectorstore chargé")


# ==================================================
# INDEX DES VILLES, TITRES ET STATISTIQUES
# ==================================================

def doc_city_norm(metadata):
    return metadata.get("city_norm") or normalize(metadata.get("city", ""))


def doc_title_norm(metadata):
    return metadata.get("title_norm") or normalize(metadata.get("title", ""))


# Villes connues, les plus longues d'abord
# (pour trouver "la celle saint cloud" avant "saint cloud")
KNOWN_CITIES = sorted(
    {doc_city_norm(d.metadata) for d in ALL_DOCS if len(doc_city_norm(d.metadata)) >= 3},
    key=len,
    reverse=True,
)

# Titres assez précis pour être recherchés tels quels dans la question
# (au moins 2 mots et 10 caractères, pour ignorer des titres comme "FESTIVAL")
KNOWN_TITLES = {
    doc_title_norm(d.metadata)
    for d in ALL_DOCS
    if len(doc_title_norm(d.metadata)) >= 10
    and len(doc_title_norm(d.metadata).split()) >= 2
}


def build_dataset_info():
    """
    Petit résumé du dataset (calculé une seule fois au démarrage).
    """

    events = {}
    for doc in ALL_DOCS:
        uid = doc.metadata.get("uid") or doc.metadata.get("title")
        events[uid] = doc.metadata

    cities = Counter(m.get("city", "") for m in events.values() if m.get("city"))
    regions = Counter(m.get("region", "") for m in events.values() if m.get("region"))

    top_cities = ", ".join(f"{city} ({count})" for city, count in cities.most_common(10))
    region_list = ", ".join(regions.keys()) or "Île-de-France"

    return (
        f"Nombre d'événements indexés : {len(events)}\n"
        f"Région couverte : {region_list}\n"
        f"Nombre de villes différentes : {len(cities)}\n"
        f"Villes ayant le plus d'événements : {top_cities}"
    )


DATASET_INFO = build_dataset_info()


# ==================================================
# ANALYSE DE LA QUESTION
# ==================================================

def parse_question(question):
    """
    Repère dans la question : la ville, le jour, le mois et l'année.
    Exemple : "Quel événement est prévu à Paris le 1er décembre 2026 ?"
    -> {"city": "paris", "day": 1, "month": 12, "year": 2026}
    """

    text = f" {normalize(question)} "

    filters = {}

    for city in KNOWN_CITIES:
        if f" {city} " in text:
            filters["city"] = city
            break

    year_match = re.search(r"\b(20\d{2})\b", text)
    if year_match:
        filters["year"] = int(year_match.group(1))

    for name, number in MOIS.items():
        if f" {name} " in text:
            filters["month"] = number
            break

    day_match = re.search(
        r"\b(\d{1,2})(?:er)?\s+(" + "|".join(MOIS.keys()) + r")\b",
        text,
    )
    if day_match:
        filters["day"] = int(day_match.group(1))

    return filters


def make_filter(filters):
    """
    Construit la fonction de filtre utilisée par FAISS.
    """

    def keep(metadata):
        if "city" in filters and doc_city_norm(metadata) != filters["city"]:
            return False
        if "year" in filters and metadata.get("year") != filters["year"]:
            return False
        if "month" in filters and metadata.get("month") != filters["month"]:
            return False
        if "day" in filters and metadata.get("day") != filters["day"]:
            return False
        return True

    return keep


def find_title_docs(question):
    """
    Retourne les documents dont le titre apparaît dans la question.
    """

    text = f" {normalize(question)} "
    matched = {title for title in KNOWN_TITLES if f" {title} " in text}

    return [d for d in ALL_DOCS if doc_title_norm(d.metadata) in matched]


def deduplicate(documents):
    """
    Un même événement peut avoir plusieurs chunks : on n'en garde qu'un.
    """

    seen = set()
    unique = []

    for doc in documents:
        key = doc.metadata.get("uid") or doc.metadata.get("title")
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)

    return unique


# ==================================================
# RETRIEVAL
# ==================================================

def retrieve(question):
    """
    1. Événements dont le titre est cité dans la question.
    2. Recherche filtrée par ville / date si la question en contient
       (on élargit le filtre si rien n'est trouvé).
    3. Sinon, recherche sémantique classique.
    """

    title_docs = find_title_docs(question)
    filters = parse_question(question)

    # Du filtre le plus précis au plus large
    attempts = []
    if filters:
        attempts.append(filters)
        if "day" in filters:
            attempts.append({k: v for k, v in filters.items() if k != "day"})
        if "city" in filters and len(filters) > 1:
            attempts.append({"city": filters["city"]})

    for attempt in attempts:
        found = vectorstore.similarity_search(
            question,
            k=K_FILTERED,
            filter=make_filter(attempt),
            fetch_k=TOTAL_CHUNKS,
        )
        if found:
            return deduplicate(title_docs + found)

    found = vectorstore.similarity_search(question, k=K_DEFAULT)

    return deduplicate(title_docs + found)


# ==================================================
# MISTRAL
# ==================================================

print("Connexion à Mistral...")

llm = ChatMistralAI(
    model=MISTRAL_MODEL,
    temperature=0.1,
    api_key=API_KEY,
)

print("Client Mistral initialisé")


# ==================================================
# PROMPT TEMPLATE
# ==================================================

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ]
)


# ==================================================
# CONSTRUCTION DU CONTEXTE
# ==================================================

def build_context(retrieved_documents):

    chunks = []

    for doc in retrieved_documents:

        metadata = doc.metadata

        chunks.append(
            f"""
Titre : {metadata.get("title", "")}

Ville : {metadata.get("city", "")}

Lieu : {metadata.get("location", "")}

Date : {metadata.get("date", "")}

Contenu :
{doc.page_content[:1000]}
"""
        )

    return "\n\n---\n\n".join(chunks)


# ==================================================
# RAG
# ==================================================

def answer_question_with_metrics(question: str):

    total_start = time.perf_counter()

    retrieval_start = time.perf_counter()
    retrieved_documents = retrieve(question)
    retrieval_time = time.perf_counter() - retrieval_start

    if not retrieved_documents:
        return {
            "answer": (
                "Je ne dispose pas de suffisamment "
                "d'informations dans les événements indexés."
            ),
            "retrieval_time_seconds": retrieval_time,
            "context_time_seconds": 0.0,
            "prompt_time_seconds": 0.0,
            "generation_time_seconds": 0.0,
            "total_time_seconds": time.perf_counter() - total_start,
            "retrieved_documents": retrieved_documents,
        }

    context_start = time.perf_counter()
    context = build_context(retrieved_documents)
    context_time = time.perf_counter() - context_start

    prompt_start = time.perf_counter()
    messages = prompt.format_messages(
        question=question,
        dataset_info=DATASET_INFO,
        context=context,
    )
    prompt_time = time.perf_counter() - prompt_start

    generation_start = time.perf_counter()
    try:
        response = llm.invoke(messages)
        answer = response.content
    except Exception as error:
        answer = (
            "Erreur lors de l'appel Mistral : "
            f"{error}"
        )
    generation_time = time.perf_counter() - generation_start

    return {
        "answer": answer,
        "retrieval_time_seconds": retrieval_time,
        "context_time_seconds": context_time,
        "prompt_time_seconds": prompt_time,
        "generation_time_seconds": generation_time,
        "total_time_seconds": time.perf_counter() - total_start,
        "retrieved_documents": retrieved_documents,
    }


def answer_question(question: str):
    return answer_question_with_metrics(question)["answer"]


# ==================================================
# INTERFACE CLI
# ==================================================

def main():

    print("\n")
    print("=" * 60)
    print("CHATBOT RAG OPENAGENDA")
    print("=" * 60)
    print("Tape 'quit' pour quitter.\n")

    while True:

        question = input("Question : ").strip()

        if question.lower() in {
            "quit",
            "exit",
            "q",
        }:
            print("Au revoir !")
            break

        if not question:
            continue

        print("\nRecherche...\n")

        answer = answer_question(question)

        print("Réponse :\n")
        print(answer)

        print("\n" + "-" * 80 + "\n")


if __name__ == "__main__":
    main()
import os

from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI


# Même modèle de génération que src/chatbot.py
MISTRAL_MODEL = "mistral-small-latest"


def test_mistral_generation():
    """
    Vérifie que l'API de génération Mistral répond
    (clé valide, plan API actif, modèle disponible).
    """

    load_dotenv()

    api_key = os.getenv("MISTRAL_API_KEY")

    assert api_key, (
        "MISTRAL_API_KEY est absente. "
        "Ajoute-la dans un fichier .env à la racine du projet."
    )

    llm = ChatMistralAI(
        model=MISTRAL_MODEL,
        temperature=0,
        api_key=api_key,
    )

    response = llm.invoke("Réponds uniquement : Bonjour")

    assert response.content, "Mistral a renvoyé une réponse vide."

    print(response.content)


if __name__ == "__main__":
    test_mistral_generation()

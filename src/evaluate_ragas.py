import os
import time
import types

from importlib import import_module
from pathlib import Path

import pandas as pd

from dotenv import load_dotenv

from langchain_mistralai import ChatMistralAI


# ==================================================
# RAGAS IMPORTS
# ==================================================

def load_ragas_components():

    import sys

    # Required workaround for Ragas 0.2.x
    if "langchain_community.chat_models.vertexai" not in sys.modules:

        vertexai_module = types.ModuleType(
            "langchain_community.chat_models.vertexai"
        )

        class ChatVertexAI:
            pass

        vertexai_module.ChatVertexAI = ChatVertexAI

        sys.modules[
            "langchain_community.chat_models.vertexai"
        ] = vertexai_module

    ragas_package = import_module("ragas")

    ragas_embeddings = import_module(
        "ragas.embeddings"
    )

    ragas_llms = import_module(
        "ragas.llms"
    )

    run_config_module = import_module(
        "ragas.run_config"
    )

    answer_module = import_module(
        "ragas.metrics._answer_relevance"
    )

    recall_module = import_module(
        "ragas.metrics._context_recall"
    )

    faithfulness_module = import_module(
        "ragas.metrics._faithfulness"
    )

    dataset_module = import_module(
        "datasets"
    )

    return (
        dataset_module.Dataset,
        ragas_package.evaluate,
        ragas_embeddings.LangchainEmbeddingsWrapper,
        ragas_llms.LangchainLLMWrapper,
        run_config_module.RunConfig,
        answer_module.answer_relevancy,
        recall_module.context_recall,
        faithfulness_module.faithfulness,
    )


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_FILE = (
    PROJECT_ROOT
    / "data"
    / "evaluation_questions.csv"
)

RESULTS_FILE = (
    PROJECT_ROOT
    / "data"
    / "evaluation_results_ragas.csv"
)

# LLM "juge" utilisé par RAGAS pour noter les réponses
# (plus capable que le modèle du chatbot)
JUDGE_MODEL = "mistral-small-latest"

API_ERROR_PREFIX = "Erreur lors de l'appel Mistral"
MIN_REQUEST_INTERVAL = 1.1

BENCHMARK_SECONDS = {
    "retrieval": 1.0,
    "generation": 5.0,
    "total": 6.0,
}


# ==================================================
# MAIN
# ==================================================

def main():

    (
        Dataset,
        evaluate,
        LangchainEmbeddingsWrapper,
        LangchainLLMWrapper,
        RunConfig,
        answer_relevancy,
        context_recall,
        faithfulness,
    ) = load_ragas_components()

    # On évalue le VRAI chatbot (même retrieval, même filtres, même prompt)
    from chatbot import (
        answer_question_with_metrics,
        build_context,
        embeddings,
    )

    load_dotenv(
        PROJECT_ROOT / ".env"
    )

    api_key = os.getenv(
        "MISTRAL_API_KEY"
    )

    if not api_key:
        raise RuntimeError(
            "MISTRAL_API_KEY absente."
        )

    questions = pd.read_csv(
        QUESTIONS_FILE
    )

    judge_llm = ChatMistralAI(
        model=JUDGE_MODEL,
        temperature=0,
        api_key=api_key,
    )

    rows = []

    print(
        "\n========== EVALUATION RAGAS ==========\n"
    )

    for _, row in questions.iterrows():

        question = row["question"]

        ground_truth = row[
            "expected_answer"
        ]

        metrics = answer_question_with_metrics(
            question
        )

        answer = str(
            metrics["answer"]
        )

        if answer.lstrip().startswith(API_ERROR_PREFIX):
            print(f"Erreur pour '{question}' :")
            print(answer)
            break

        # Un contexte par document, au même format que celui envoyé au LLM
        contexts = [
            build_context([doc]).strip()
            for doc in metrics["retrieved_documents"]
        ]

        retrieval_time = metrics["retrieval_time_seconds"]
        generation_time = metrics["generation_time_seconds"]
        total_time = metrics["total_time_seconds"]

        rows.append(
            {
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ground_truth,
                "retrieval_time_seconds": retrieval_time,
                "generation_time_seconds": generation_time,
                "total_time_seconds": total_time,
                "benchmark_ok": (
                    retrieval_time
                    <= BENCHMARK_SECONDS["retrieval"]
                    and generation_time
                    <= BENCHMARK_SECONDS["generation"]
                    and total_time
                    <= BENCHMARK_SECONDS["total"]
                ),
            }
        )

        print(
            f"✓ {question}"
        )

        time.sleep(MIN_REQUEST_INTERVAL)

    if not rows:
        print("Aucun résultat à évaluer.")
        return

    dataset = Dataset.from_list(
        [
            {
                "question": row["question"],
                "answer": row["answer"],
                "contexts": row["contexts"],
                "ground_truth": row["ground_truth"],
            }
            for row in rows
        ]
    )

    ragas_llm = (
        LangchainLLMWrapper(
            judge_llm
        )
    )

    ragas_embeddings = (
        LangchainEmbeddingsWrapper(
            embeddings
        )
    )

    print(
        "\nCalcul des métriques RAGAS (peut prendre quelques minutes)...\n"
    )

    result = evaluate(
        dataset,
        metrics=[
            answer_relevancy,
            context_recall,
            faithfulness,
        ],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        # 1 appel à la fois pour éviter les erreurs 429 de l'API Mistral
        run_config=RunConfig(
            max_workers=1,
            max_retries=5,
            timeout=120,
        ),
    )

    metrics_df = (
        result.to_pandas()
        .reset_index(drop=True)
    )

    timing_df = pd.DataFrame(
        [
            {
                "question": row["question"],
                "retrieval_time_seconds": row[
                    "retrieval_time_seconds"
                ],
                "generation_time_seconds": row[
                    "generation_time_seconds"
                ],
                "total_time_seconds": row[
                    "total_time_seconds"
                ],
                "benchmark_ok": row[
                    "benchmark_ok"
                ],
            }
            for row in rows
        ]
    )

    final_df = pd.concat(
        [
            timing_df,
            metrics_df.drop(
                columns=["question", "user_input"],
                errors="ignore",
            ),
        ],
        axis=1,
    )

    final_df.to_csv(
        RESULTS_FILE,
        index=False,
    )

    scores = metrics_df.mean(
        numeric_only=True
    )

    overall_score = (
        scores.mean()
    )

    print(
        "\n========== SCORES MOYENS ==========\n"
    )

    for metric, value in scores.items():

        print(
            f"{metric}: "
            f"{value:.3f}"
        )

    print(
        f"\nSCORE GLOBAL : "
        f"{overall_score:.2%}"
    )

    print(
        "\n========== BENCHMARK ==========\n"
    )

    print(
        f"Retrieval moyen : "
        f"{timing_df['retrieval_time_seconds'].mean():.2f}s"
    )

    print(
        f"Génération moyenne : "
        f"{timing_df['generation_time_seconds'].mean():.2f}s"
    )

    print(
        f"Temps total moyen : "
        f"{timing_df['total_time_seconds'].mean():.2f}s"
    )

    print(
        f"\nRésultats sauvegardés : "
        f"{RESULTS_FILE}"
    )

    print(
        f"Benchmark respecté : "
        f"{sum(row['benchmark_ok'] for row in rows)}/"
        f"{len(rows)}"
    )


if __name__ == "__main__":
    main()
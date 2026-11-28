# Puls-Events RAG

## Contexte

Puls-Events souhaite proposer une plateforme capable de recommander des événements culturels en fonction des préférences des utilisateurs, de leur localisation et de la période recherchée.

L'objectif de ce projet est de réaliser un Proof of Concept (POC) d'un chatbot utilisant une architecture RAG (Retrieval-Augmented Generation). Le chatbot retrouve les événements les plus pertinents dans une base vectorielle FAISS, puis génère une réponse avec le modèle Mistral.

La source de données retenue est le jeu de données public [Événements publics OpenAgenda](https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda).

## Objectifs du projet

Le POC permet de :

- récupérer les événements depuis OpenAgenda
- limiter les données à un périmètre géographique défini (Île-de-France)
- conserver uniquement les événements récents, âgés de moins d'un an
- nettoyer et structurer les données
- générer des embeddings pour les événements avec Mistral
- construire et reconstruire une base vectorielle FAISS
- rechercher les événements avec LangChain
- générer des réponses avec Mistral
- évaluer la qualité des réponses à partir d'un jeu de questions-réponses annoté

## Choix techniques

| Composant | Choix | Justification |
|---|---|---|
| Embeddings | `mistral-embed` (1024 dimensions) | Modèle demandé par l'énoncé, multilingue (données en français) |
| Base vectorielle | FAISS (`faiss-cpu`) | Recherche rapide en local, sans serveur |
| Orchestration | LangChain | Documents, découpage, recherche et prompts |
| Génération | `mistral-small-latest` | Meilleur respect du prompt que `ministral-3b-2512`, temps de réponse compatible avec le benchmark |
| Évaluation | Similarité cosine et Ragas | Mesure de forme (cosine) et mesures de qualité RAG (Ragas) |

Le modèle d'embeddings est défini à un seul endroit : [`src/embeddings_config.py`](src/embeddings_config.py). Tous les scripts (construction de l'index, chatbot, évaluations, tests) l'utilisent, ce qui garantit que la recherche se fait avec le même modèle que celui qui a construit l'index FAISS.

## Installation

Le projet s'exécute sous **WSL (Ubuntu)**.

> **Performance :** placer le projet dans le système de fichiers Linux de WSL (par exemple `~/projets/puls-events-rag`) et non sur un disque Windows (`/mnt/c`, `/mnt/d`). Depuis `/mnt/...`, l'accès aux fichiers est très lent et le chargement des bibliothèques peut prendre plusieurs minutes.

```bash
cd ~/projets/puls-events-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pour travailler dans VS Code, ouvrir le projet depuis le terminal WSL avec `code .` (l'indicateur `WSL: Ubuntu` doit apparaître en bas à gauche).

## Configuration Mistral

Crée un fichier `.env` à la racine du projet :

```text
MISTRAL_API_KEY=ta_cle_api_mistral
```

Le fichier `.env` est ignoré par Git. Ne publie jamais la clé API dans le dépôt.

La clé est utilisée à la fois pour les embeddings (`mistral-embed`) et pour la génération (`mistral-small-latest`). Le compte Mistral doit avoir un plan API actif (par exemple « Pay-as-you-go ») ; sinon l'API renvoie une erreur `402 billing_no_api_budget_configured`.

Pour vérifier uniquement la présence de la clé sans l'afficher :

```bash
python -c "import os; from dotenv import load_dotenv; load_dotenv(); print(bool(os.getenv('MISTRAL_API_KEY')))"
```

### Limite API Mistral

Une erreur HTTP `429 Rate limit exceeded` signifie que la requête est refusée par la limite du compte ou du workspace Mistral. Il suffit généralement de relancer la commande. Vérifie les menus **Usage** et **Limites** dans la console Mistral.

## Étapes du projet

### Étape 1 - Extraction et préparation des données

Le périmètre géographique retenu pour le POC est l'Île-de-France.

Le script [`src/extract.py`](src/extract.py) récupère les événements depuis l'API OpenDataSoft qui expose le jeu de données OpenAgenda. Les événements sont filtrés sur la région Île-de-France et enregistrés dans `data/events_raw.csv`.

Le script [`src/preprocess.py`](src/preprocess.py) :

- sélectionne les colonnes utiles
- supprime les événements sans titre
- convertit les dates au format datetime
- supprime les dates invalides
- conserve les événements dont la date est postérieure à la date d'il y a un an
- produit le fichier nettoyé `data/events_filtered.csv`

Le filtre « moins d'un an » dépend de la date d'exécution : le nombre d'événements peut donc légèrement varier d'une exécution à l'autre.

```bash
python src/extract.py
python src/preprocess.py
```

### Étape 2 - Vectorisation et indexation FAISS

Le script [`src/build_vectorstore.py`](src/build_vectorstore.py) :

- charge les événements nettoyés
- construit un document LangChain par événement contenant : titre, description, mots-clés, ville, lieu, catégorie et date écrite en français (ex. « 19 décembre 2026 à 19h00 », heure de Paris)
- ajoute des métadonnées utilisées pour le filtrage : titre, ville, lieu, région, catégorie, jour, mois, année
- découpe les textes en chunks de 500 caractères avec un chevauchement de 50 caractères
- génère les embeddings avec `mistral-embed` (1024 dimensions)
- crée un index FAISS et l'enregistre dans `vectorstore/`

```text
vectorstore/index.faiss
vectorstore/index.pkl
```

Pour reconstruire l'index (environ 1 à 2 minutes, quelques centimes de crédit Mistral) :

```bash
python src/build_vectorstore.py
```

L'index doit être reconstruit après toute modification des données ou du modèle d'embeddings.

### Étape 3 - Chatbot RAG

Le script [`src/chatbot.py`](src/chatbot.py) :

1. **Analyse la question** : détecte une ville connue, un jour, un mois et une année (ex. « Paris en décembre 2026 »), ainsi qu'un éventuel titre d'événement cité.
2. **Recherche les événements** :
   - si un titre est cité, l'événement correspondant est placé en premier
   - si une ville ou une date est détectée, la recherche FAISS est limitée aux événements correspondants (`k = 10`) ; le filtre est élargi progressivement si rien n'est trouvé
   - sinon, recherche sémantique classique (`k = 15`)
   - un même événement découpé en plusieurs chunks n'est conservé qu'une fois
3. **Construit le contexte** : titre, ville, lieu, date et contenu de chaque événement, plus un résumé du dataset (nombre d'événements, villes principales) pour les questions générales.
4. **Génère la réponse** avec `mistral-small-latest`, avec un prompt qui interdit d'inventer des informations.

Le paramètre `k` correspond au nombre de documents transmis au modèle. Une valeur trop faible fait manquer des événements pertinents ; une valeur trop élevée ajoute du bruit dans le contexte et augmente le temps et le coût de génération.

```bash
python src/chatbot.py
```

Tape `quit`, `exit` ou `q` pour arrêter le chatbot.

## Tests

```bash
python -m pytest tests -q
```

Les tests couvrent les événements filtrés, les embeddings Mistral (vecteurs de 1024 dimensions), l'index FAISS (fichiers, dimension, cohérence index / documents) et les métadonnées retournées par la recherche. Les tests d'embeddings et de l'index appellent l'API Mistral et nécessitent donc une clé valide.

Le test [`tests/test_mistral.py`](tests/test_mistral.py) vérifie séparément la connexion à l'API de génération :

```bash
python tests/test_mistral.py
```

## Évaluation du RAG

### Jeu de questions

Le fichier `data/evaluation_questions.csv` contient 16 questions annotées (concert, festival, ville, date, périmètre, information absente, recommandation). Les réponses attendues sont alignées sur les événements réellement présents dans l'index. Deux questions portent volontairement sur des informations absentes (« Scène ouverte #48 », prix d'un concert) : le chatbot doit refuser d'inventer.

Le fichier doit être enregistré en UTF-8 (ne pas l'enregistrer avec Excel).

### Similarité cosine

Le script [`src/evaluate_rag.py`](src/evaluate_rag.py) compare chaque réponse générée avec la réponse attendue, mesure les temps de recherche et de génération, et sauvegarde les résultats dans `data/evaluation_results.csv`.

```bash
python src/evaluate_rag.py
```

La similarité est calculée avec `paraphrase-multilingual-MiniLM-L12-v2`. Ce modèle sert uniquement d'instrument de mesure : il est indépendant du modèle d'embeddings du chatbot.

Le seuil de similarité est fixé à `0.70`. La similarité cosine mesure la ressemblance de forme entre deux textes, pas leur justesse. Exemple : à la question « Quelle est la date de Scène ouverte #48 ? », le chatbot répond correctement que l'événement n'est pas indexé et propose d'autres scènes ouvertes ; la réponse est juste, mais obtient une similarité de 0,13 car sa formulation diffère de la réponse de référence. C'est pourquoi la cosine est complétée par Ragas.

Benchmark de temps : recherche ≤ 1 s, génération ≤ 5 s, total ≤ 6 s.

### Évaluation avec Ragas

Le script [`src/evaluate_ragas.py`](src/evaluate_ragas.py) évalue le chatbot réel (même recherche, mêmes filtres et même prompt que `src/chatbot.py`) avec trois métriques. Le modèle `mistral-small-latest` est utilisé comme juge.

| Métrique | Ce qu'elle mesure |
|---|---|
| `faithfulness` | La réponse s'appuie uniquement sur le contexte (pas d'invention) |
| `context_recall` | Les documents retrouvés contiennent les informations de la réponse attendue |
| `answer_relevancy` | La réponse répond directement à la question |

Ragas est installé dans l'environnement isolé `.venv-ragas`, afin de préserver la stabilité du chatbot principal.

> **Important :** `.venv-ragas` doit être créé avec **Python 3.12**. La version `ragas==0.2.15` n'est pas compatible avec Python 3.14 (erreur `Timeout should be used inside a task` et scores `nan`).

Installation (avec [uv](https://docs.astral.sh/uv/), qui télécharge Python 3.12 automatiquement) :

```bash
uv venv .venv-ragas --python 3.12
source .venv-ragas/bin/activate
uv pip install -r requirements-ragas.txt
```

Lancement :

```bash
source .venv-ragas/bin/activate
python src/evaluate_ragas.py
```

Les résultats sont sauvegardés dans `data/evaluation_results_ragas.csv`. Le calcul prend environ 2 à 3 minutes et consomme du crédit API Mistral.

### Interpréter les erreurs : recherche ou génération ?

- **Erreur de recherche** : l'événement attendu n'est pas dans les documents retrouvés. Le `context_recall` est bas et la réponse est souvent « Je ne dispose pas de suffisamment d'informations ». Leviers : embeddings, contenu indexé, filtres, valeur de `k`.
- **Erreur de génération** : l'événement est bien retrouvé, mais la réponse est fausse, incomplète ou contient des informations inventées. La `faithfulness` ou l'`answer_relevancy` est basse. Leviers : prompt, modèle de génération.

### Résultats

| Mesure | Résultat |
|---|---|
| Score global Ragas | **79,16 %** |
| Faithfulness | **0,938** |
| Answer relevancy | 0,776 |
| Context recall | 0,661 |
| Similarité cosine moyenne | 62,4 % (5 réponses sur 16 au-dessus du seuil de 0,70) |
| Temps de réponse moyen | 1,77 s (recherche 0,24 s, génération 1,53 s) |
| Benchmark de temps | Respecté pour 16 questions sur 16 |

- **Faithfulness 0,938** : le chatbot s'appuie sur le contexte et n'invente quasiment pas d'informations.
- **Context recall 0,661** : la recherche retrouve la bonne information dans environ deux cas sur trois ; c'est le principal axe d'amélioration.
- **Similarité cosine** : elle mesure la forme, pas la justesse. Exemple : pour « Scène ouverte #48 », le chatbot répond correctement que l'événement n'est pas indexé, mais la similarité n'est que de 0,13.

Benchmark de temps respecté sur 16/16 questions pour toutes les versions. Temps moyen v3 : recherche 0,24 s, génération 1,53 s, total 1,77 s.

Les scores peuvent varier légèrement d'une exécution à l'autre, car les réponses du modèle ne sont pas strictement identiques.

**Corrections apportées entre v1 et v2 :**

- le titre de l'événement est désormais indexé (auparavant, la description était dupliquée à sa place)
- les dates sont indexées en français lisible et le lieu est ajouté au document
- filtrage par ville et par date, et recherche par titre exact
- réponses attendues alignées sur le corpus réellement indexé
- modèle de génération `mistral-small-latest`

**v3 : passage aux embeddings `mistral-embed`, conformément à l'énoncé.**

**Analyse :**

- La **faithfulness** atteint 0,938 : le chatbot s'appuie sur le contexte et n'invente quasiment pas d'informations.
- Le **context recall** est stable (0,66) entre v2 et v3 : la qualité de la recherche est équivalente, une grande partie du travail étant réalisée par les filtres ville / date et la recherche par titre. C'est le principal axe d'amélioration.
- L'**answer relevancy** progresse, mais Ragas calcule cette métrique avec les embeddings du chatbot (MiniLM en v2, `mistral-embed` en v3) : la comparaison est donc à interpréter avec prudence. Faithfulness et context recall sont évaluées par le même juge dans les deux versions et sont directement comparables.
- La baisse de la similarité cosine entre v2 et v3 provient essentiellement de la question « Scène ouverte #48 » (1,00 → 0,13), dont la réponse reste correcte (voir ci-dessus).
- `mistral-embed` ajoute un appel API à chaque question : le temps de recherche passe d'environ 0,04 s à 0,24 s, ce qui reste largement sous le benchmark d'une seconde.

## Architecture

```text
OpenAgenda / OpenDataSoft
            |
            v
    src/extract.py
            |
            v
    data/events_raw.csv
            |
            v
   src/preprocess.py
            |
            v
  data/events_filtered.csv
            |
            v
 src/build_vectorstore.py  --->  Embeddings mistral-embed
            |
            v
     FAISS (vectorstore/)
            |
            v
 src/chatbot.py : analyse de la question -> filtres ville / date -> recherche FAISS (LangChain)
            |
            v
   Mistral (mistral-small-latest)
            |
            v
         Réponse
```

## Structure du projet

```text
puls-events-rag/
├── data/                         (non versionné)
│   ├── events_raw.csv
│   ├── events_filtered.csv
│   ├── evaluation_questions.csv
│   ├── evaluation_results.csv
│   └── evaluation_results_ragas.csv
├── notebooks/
│   └── exploration_openagenda.ipynb
├── src/
│   ├── extract.py
│   ├── preprocess.py
│   ├── embeddings_config.py
│   ├── build_vectorstore.py
│   ├── chatbot.py
│   ├── evaluate_rag.py
│   └── evaluate_ragas.py
├── tests/
│   ├── test_embedding.py
│   ├── test_events.py
│   ├── test_install.py
│   ├── test_mistral.py
│   └── test_vectorstore.py
├── vectorstore/
│   ├── index.faiss
│   └── index.pkl
├── docs/
│   ├── rapport_technique_puls_events.docx
│   └── presentation_puls_events_rag.pptx
├── requirements.txt
├── requirements-ragas.txt
└── README.md
```

## Données

Les fichiers du dossier `data/` ne sont pas versionnés dans GitHub en raison de leur taille. L'index `vectorstore/` est versionné, ce qui permet de lancer le chatbot sans reconstruire les données.

Pour tout reconstruire :

```bash
python src/extract.py
python src/preprocess.py
python src/build_vectorstore.py
```

## Avancement global

- Extraction et préparation des données : validée.
- Embeddings `mistral-embed` et index FAISS : validés.
- Chatbot RAG avec Mistral : validé.
- Évaluation cosine : `evaluate_rag.py`.
- Évaluation Ragas : `evaluate_ragas.py`, avec l'environnement `.venv-ragas`.
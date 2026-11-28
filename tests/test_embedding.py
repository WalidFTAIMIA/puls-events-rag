import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embeddings_config import get_embeddings


def test_mistral_embedding_dimension():
    vector = get_embeddings().embed_query("Festival de musique à Paris")

    # mistral-embed produit des vecteurs de 1024 dimensions
    assert len(vector) == 1024
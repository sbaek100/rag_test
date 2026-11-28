"""CPU-only text embeddings for ingestion and RaA query execution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_CACHE = PROJECT_ROOT / ".venv" / "model_cache" / "sentence_transformers"


class SentenceTransformerEmbedder:
    """Small Sentence Transformers model forced onto CPU.

    The object structurally implements ``src.control_plane.raa_pipeline.Embedder``
    and is shared by corpus ingestion and query-time retrieval.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        batch_size: int = 32,
        cache_dir: Optional[Path] = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "sentence-transformers is not installed; install requirements.txt in .venv"
            ) from error

        self.model_name = model_name
        self.batch_size = batch_size
        configured_cache = os.environ.get("SENTENCE_TRANSFORMERS_HOME")
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir)
        elif configured_cache:
            self.cache_dir = Path(configured_cache)
        else:
            self.cache_dir = DEFAULT_MODEL_CACHE
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = SentenceTransformer(
            model_name,
            device="cpu",
            cache_folder=str(self.cache_dir),
            trust_remote_code=False,
            local_files_only=True,
        )
        device = str(getattr(self._model, "device", "cpu"))
        if not device.startswith("cpu"):
            raise RuntimeError("GPU use is forbidden; model loaded on {}".format(device))
        dimension = self._model.get_sentence_embedding_dimension()
        if dimension is None or int(dimension) <= 0:
            raise RuntimeError("embedding model did not report a valid dimension")
        self.dim = int(dimension)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        values = list(texts)
        if not values:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in values):
            raise ValueError("all embedding inputs must be non-empty strings")
        vectors = self._model.encode(
            values,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            device="cpu",
        )
        output = vectors.tolist()
        if any(len(vector) != self.dim for vector in output):
            raise RuntimeError("embedding dimension mismatch")
        return [[float(value) for value in vector] for vector in output]

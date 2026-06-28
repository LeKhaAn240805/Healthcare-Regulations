"""
embedder.py — Tạo vector embedding cho văn bản tiếng Việt.

Sử dụng sentence-transformers với model đa ngôn ngữ hỗ trợ tốt tiếng Việt.
Model mặc định: paraphrase-multilingual-mpnet-base-v2 (~420MB)
Model cao cấp hơn: keepitreal/vietnamese-sbert (ViSBERT, ~300MB)
"""
import numpy as np
from pathlib import Path
from typing import List, Union

from sentence_transformers import SentenceTransformer
from loguru import logger


class TextEmbedder:
    """
    Wrapper quanh SentenceTransformer.
    Hỗ trợ batch encoding và caching model.
    """

    _instance_cache: dict = {}   # class-level model cache

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = self._load_model(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"[TextEmbedder] Model: {model_name}  dim={self.dim}")

    # ── Public API ───────────────────────────────────────────

    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Chuyển đổi văn bản → numpy float32 array (n, dim).
        texts có thể là string hoặc list of strings.
        """
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,   # cosine similarity sẽ tương đương dot product
        )
        return embeddings.astype(np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        """Encode một chuỗi → 1-D float32 array (dim,)."""
        return self.encode([text])[0]

    # ── Private ──────────────────────────────────────────────

    @classmethod
    def _load_model(cls, model_name: str) -> SentenceTransformer:
        if model_name not in cls._instance_cache:
            logger.info(f"[TextEmbedder] Loading model '{model_name}' …")
            cls._instance_cache[model_name] = SentenceTransformer(model_name)
        return cls._instance_cache[model_name]

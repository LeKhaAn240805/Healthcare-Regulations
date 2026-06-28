"""
embedder_dangvantuan.py — Tạo vector embedding cho văn bản tiếng Việt

Model:
https://huggingface.co/dangvantuan/vietnamese-document-embedding
"""

import numpy as np
import torch
from typing import List, Union
from transformers import AutoTokenizer, AutoModel
from loguru import logger


class TextEmbedder:
    """
    Wrapper tạo embedding cho văn bản tiếng Việt
    """

    _instance_cache = {}

    def __init__(self, model_name: str = "dangvantuan/vietnamese-document-embedding"):

        self.model_name = model_name

        self.tokenizer, self.model = self._load_model(model_name)

        # Tự động dùng GPU nếu có
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        self.dim = self.model.config.hidden_size
        
        # Bạn có thể tự do set max_length lên 1500, 4000 hoặc 8096 tùy ý
        self.max_length = 1500 

        logger.info(
            f"[TextEmbedder] Model: {model_name} | dim={self.dim} | max_length={self.max_length} | device={self.device}"
        )

    # ───────────────────────────────────────────────────────
    # Public API
    # ───────────────────────────────────────────────────────

    def encode(self, texts: Union[str, List[str]], batch_size=4, show_progress=False) -> np.ndarray:

        if isinstance(texts, str):
            texts = [texts]

        embeddings_list = []

        for i in range(0, len(texts), batch_size):

            batch = texts[i:i+batch_size]

            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )

            inputs.pop("token_type_ids", None)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # ---------------------------------------------------------
            # BẢN VÁ LỖI TRỌNG TÂM: Tự sinh position_ids
            # Giải quyết triệt để lỗi "device-side assert" và "Index out of bounds"
            # ---------------------------------------------------------
            attention_mask = inputs["attention_mask"]
            position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)
            inputs["position_ids"] = position_ids
            # ---------------------------------------------------------

            with torch.no_grad():
                outputs = self.model(**inputs)

            embeddings = self._mean_pooling(
                outputs.last_hidden_state,
                attention_mask
            )

            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

            embeddings_list.append(
                embeddings.cpu().numpy().astype("float32")
            )

        if not embeddings_list:
            return np.array([])
            
        return np.vstack(embeddings_list)

    def encode_single(self, text: str) -> np.ndarray:
        """
        Encode 1 câu → vector (dim,)
        """
        return self.encode([text])[0]

    # ───────────────────────────────────────────────────────
    # Pooling
    # ───────────────────────────────────────────────────────

    def _mean_pooling(self, token_embeddings, attention_mask):

        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)

        return summed / counts

    # ───────────────────────────────────────────────────────
    # Load model
    # ───────────────────────────────────────────────────────

    @classmethod
    def _load_model(cls, model_name):

        if model_name not in cls._instance_cache:

            logger.info(f"[TextEmbedder] Loading model '{model_name}'")

            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )

            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True
            )

            cls._instance_cache[model_name] = (tokenizer, model)

        return cls._instance_cache[model_name]
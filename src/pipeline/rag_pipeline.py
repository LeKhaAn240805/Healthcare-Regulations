from __future__ import annotations

import time
import importlib
from typing import List, Dict, Any, Optional, Iterator

from loguru import logger

import config as cfg
from src.retrieval.retriever import FAISSRetriever, RetrievalResult
from src.generation.answer_generator import AnswerGenerator, GenerationResult

# ─────────────────────────────────────────────────────────────
# Helper để load Embedder từ Config
# ─────────────────────────────────────────────────────────────

def load_embedder_from_config():
    try:
        module_path, class_name = cfg.EMBEDDER_CLASS.rsplit(".", 1)
        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)
        
        # Thêm tham số model_name vào đây
        return cls(model_name=cfg.EMBEDDING_MODEL_NAME) 
    except Exception as e:
        logger.error(f"❌ Lỗi load embedder: {e}")
        raise e

# ─────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────

class RAGPipeline:

    def __init__(
        self,
        embedder: Any,
        retriever: FAISSRetriever,
        generator: AnswerGenerator,
        top_k: int = cfg.TOP_K,
        score_threshold: float = cfg.SCORE_THRESHOLD,
        use_hybrid: bool = False, 
    ):
        self.embedder = embedder
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.use_hybrid = use_hybrid

    @classmethod
    def from_config(
        cls,
        llm_provider: Optional[str] = None,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        use_hybrid: bool = False,
    ) -> "RAGPipeline":

        cfg.ensure_dirs()

        # 1. Load Embedder động từ config
        embedder = load_embedder_from_config()

        # 2. Khởi tạo Retriever
        retriever = FAISSRetriever(
            embedder=embedder,
            index_path=cfg.FAISS_INDEX_FILE,
            metadata_path=cfg.METADATA_FILE,
        )

        if cfg.FAISS_INDEX_FILE.exists():
            retriever.load_index()
        else:
            logger.warning("⚠️ FAISS index chưa được tạo. Chạy 'python scripts/build_index.py'")

        # 3. Khởi tạo Generator
        generator = AnswerGenerator(
            provider=llm_provider or cfg.LLM_PROVIDER
        )

        return cls(
            embedder=embedder,
            retriever=retriever,
            generator=generator,
            top_k=top_k or cfg.TOP_K,
            score_threshold=score_threshold or cfg.SCORE_THRESHOLD,
            use_hybrid=use_hybrid,
        )

    # ─── Query ───────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        history: Optional[List[Dict[str, str]]] = None,
        filter_type: Optional[str] = "law_article,decree_article",
    ) -> Dict[str, Any]:

        t0 = time.time()

        if not self.retriever.is_loaded:
            return {
                "answer": "⚠️ Hệ thống chưa sẵn sàng. Hãy chạy build index.",
                "sources": [],
                "retrieval_count": 0,
                "duration_ms": 0,
            }

        retrieval_results = self.retriever.search(
            query=question,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
            filter_type=filter_type,
        )

        logger.info(f"[RAG] Đã tìm thấy {len(retrieval_results)} đoạn phù hợp.")

        # Sinh câu trả lời
        result: GenerationResult = self.generator.generate(
            query=question,
            retrieval_results=retrieval_results,
            history=history,
        )

        duration_ms = round((time.time() - t0) * 1000)

        return {
            "answer": result.answer,
            "sources": result.sources,
            "retrieval_count": len(retrieval_results),
            "provider": result.provider,
            "model": result.model,
            "duration_ms": duration_ms,
        }

    def stream_query(
        self,
        question: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator[str]:
        
        if not self.retriever.is_loaded:
            yield "⚠️ Hệ thống chưa sẵn sàng."
            return

        # Chỉ search trong luật
        retrieval_results = self.retriever.search(
            query=question,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
            filter_type="law_article,decree_article",
        )

        yield from self.generator.stream(
            query=question,
            retrieval_results=retrieval_results,
            history=history,
        )

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "embedder_class": cfg.EMBEDDER_CLASS,
            "llm_provider": self.generator.provider,
            "total_chunks": self.retriever.total_chunks,
            "index_loaded": self.retriever.is_loaded,
            "top_k": self.top_k,
            "mode": "Legal RAG (Law + Decree)"
        }
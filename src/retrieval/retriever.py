"""
retriever.py — FAISS-based vector retriever cho hệ thống RAG.
"""

import json
import re
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

from loguru import logger

from .embedder_dangvantuan import TextEmbedder


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_\u00C0-\u1EF9]+", re.UNICODE)
_ARTICLE_REF_RE = re.compile(r"\b(?:điều|dieu)\s+(\d+)\b", re.IGNORECASE)
_VN_STOPWORDS = {
    "va", "và", "la", "là", "cua", "của", "cho", "trong", "theo", "nhung", "những",
    "mot", "một", "cac", "các", "duoc", "được", "khong", "không", "voi", "với", "tu", "từ",
    "den", "đến", "co", "có", "tai", "tại", "khi", "noi", "nơi", "ve", "về", "neu", "nếu",
    "thi", "thì", "doi", "đối", "voi", "với", "bao", "bao", "nhieu", "nhiêu", "bao_nhieu",
}


# ─────────────────────────────────────────────────────────────
# Result model
# ─────────────────────────────────────────────────────────────

class RetrievalResult:
    __slots__ = ("chunk", "score", "rank")

    def __init__(self, chunk: Dict[str, Any], score: float, rank: int):
        self.chunk = chunk
        self.score = score
        self.rank = rank

    @property
    def chunk_type(self) -> str:
        return self.chunk.get("type", "")

    @property
    def source_label(self) -> str:

        if self.chunk_type == "law_article":
            return (
                f"Điều {self.chunk.get('article_num')}. "
                f"{self.chunk.get('article_title','')} "
                f"(Chương {self.chunk.get('chapter_num')})"
            )

        if self.chunk_type == "decree_article":
            return (
                f"Điều {self.chunk.get('article_num')} - Nghị định 96/2023/NĐ-CP. "
                f"{self.chunk.get('article_title','')}"
            )

        return f"FAQ #{self.chunk.get('id','')}"

    def __repr__(self):

        return f"RetrievalResult(rank={self.rank}, score={self.score:.3f}, {self.source_label})"


# ─────────────────────────────────────────────────────────────
# Retriever
# ─────────────────────────────────────────────────────────────

class FAISSRetriever:

    def __init__(
        self,
        index_path: Union[str, Path],
        metadata_path: Union[str, Path],
        embedder: Optional[TextEmbedder] = None,
    ):

        self.embedder = embedder or TextEmbedder()

        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)

        self.index: Optional[faiss.IndexFlatIP] = None
        self.metadata: List[Dict[str, Any]] = []

    # ─────────────────────────────────────────────────────────
    # Build index
    # ─────────────────────────────────────────────────────────

    def build_index(self, chunks: List[Dict[str, Any]], show_progress: bool = True):

        logger.info(f"[FAISSRetriever] Building index for {len(chunks)} chunks")

        texts = [c["full_text"] for c in chunks]

        embeddings = self.embedder.encode(
            texts,
            batch_size=32,
            show_progress=show_progress
        )

        embeddings = embeddings.astype(np.float32)

        dim = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        self.metadata = chunks

        self._save()

        logger.info(f"[FAISSRetriever] Index built: {self.index.ntotal} vectors")

    # ─────────────────────────────────────────────────────────
    # Load
    # ─────────────────────────────────────────────────────────

    def load_index(self):

        if not self.index_path.exists():

            raise FileNotFoundError(
                f"Index không tồn tại: {self.index_path}\n"
                "Hãy chạy: python scripts/build_index.py"
            )

        self.index = faiss.read_index(str(self.index_path))

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        logger.info(f"[FAISSRetriever] Loaded index: {self.index.ntotal}")

    # ─────────────────────────────────────────────────────────
    # Search
    # ─────────────────────────────────────────────────────────

    # Tìm hàm search trong file này
    def search(
        self,
        query: str,
        top_k: int = 10,
        score_threshold: float = -1.0,
        filter_type: Optional[str] = None,
    ) -> List[RetrievalResult]:

        if self.index is None:
            self.load_index()

        allowed_types = None
        if filter_type and filter_type.lower() != "all":
            raw_types = [t.strip() for t in filter_type.split(",") if t.strip()]
            if raw_types:
                allowed_types = set(raw_types)

        query_vec = self.embedder.encode_single(query).reshape(1, -1)
        # Chuẩn hóa vector truy vấn để thống nhất cosine/IP giữa các loại embedder.
        faiss.normalize_L2(query_vec)

        search_k = min(self.index.ntotal, max(top_k * 8, top_k + 20))
        scores, indices = self.index.search(query_vec, search_k)

        query_lower = query.lower()
        query_tokens = self._tokenize(query_lower)
        ref_article_num = self._extract_article_num(query_lower)
        requested_types = self._resolve_requested_types(query_lower)
        preferred_type = self._resolve_preferred_type(query_lower)

        scored_candidates: List[tuple[float, float, Dict[str, Any]]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            _ = rank
            if idx < 0:
                continue

            chunk = self.metadata[idx]
            chunk_type = chunk.get("type")
            if allowed_types is not None and chunk_type not in allowed_types:
                continue

            vector_score = float(score)
            if vector_score < score_threshold:
                continue

            rerank_score = self._rerank_score(
                query=query_lower,
                query_tokens=query_tokens,
                vector_score=vector_score,
                chunk=chunk,
                preferred_type=preferred_type,
                ref_article_num=ref_article_num,
            )

            scored_candidates.append((rerank_score, vector_score, chunk))

        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        if ref_article_num is not None:
            exact_candidates = self._build_exact_article_candidates(
                ref_article_num=ref_article_num,
                allowed_types=allowed_types,
                requested_types=requested_types,
                preferred_type=preferred_type,
            )
            scored_candidates = self._merge_candidates(exact_candidates, scored_candidates)

        results: List[RetrievalResult] = []
        for rerank_score, _vector_score, chunk in scored_candidates[:top_k]:
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=rerank_score,
                    rank=len(results) + 1,
                )
            )

        return results

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
        return [t for t in tokens if len(t) > 1 and t not in _VN_STOPWORDS]

    @staticmethod
    def _extract_article_num(query_lower: str) -> Optional[int]:
        match = _ARTICLE_REF_RE.search(query_lower)
        if not match:
            return None
        try:
            return int(match.group(1))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _coerce_article_num(value: Any) -> Optional[int]:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _resolve_requested_types(query_lower: str) -> set[str]:
        asks_decree = any(k in query_lower for k in ("nghị định", "nghi dinh", "nđ", "nd", "96/2023"))
        asks_law = any(k in query_lower for k in ("luật", "luat", "15/2023", "qh15"))

        requested: set[str] = set()
        if asks_law:
            requested.add("law_article")
        if asks_decree:
            requested.add("decree_article")
        return requested

    @staticmethod
    def _resolve_preferred_type(query_lower: str) -> Optional[str]:
        requested = FAISSRetriever._resolve_requested_types(query_lower)
        if requested == {"decree_article"}:
            return "decree_article"
        if requested == {"law_article"}:
            return "law_article"
        return None

    def _build_exact_article_candidates(
        self,
        ref_article_num: int,
        allowed_types: Optional[set[str]],
        requested_types: set[str],
        preferred_type: Optional[str],
    ) -> List[tuple[float, float, Dict[str, Any]]]:
        candidates: List[tuple[float, float, Dict[str, Any]]] = []

        for chunk in self.metadata:
            chunk_type = chunk.get("type")
            if allowed_types is not None and chunk_type not in allowed_types:
                continue
            if requested_types and chunk_type not in requested_types:
                continue

            article_num = self._coerce_article_num(chunk.get("article_num"))
            if article_num != ref_article_num:
                continue

            score = 0.997
            if chunk_type == "law_article":
                score = 0.998
            if chunk_type == "decree_article":
                score = 0.998
            if preferred_type and chunk_type == preferred_type:
                score = 0.999

            candidates.append((score, score, chunk))

        type_order = {
            "law_article": 1,
            "decree_article": 2,
        }
        if preferred_type:
            type_order[preferred_type] = 0

        candidates.sort(key=lambda item: (-item[0], type_order.get(item[2].get("type"), 9)))
        return candidates

    @staticmethod
    def _merge_candidates(
        exact_candidates: List[tuple[float, float, Dict[str, Any]]],
        scored_candidates: List[tuple[float, float, Dict[str, Any]]],
    ) -> List[tuple[float, float, Dict[str, Any]]]:
        merged: List[tuple[float, float, Dict[str, Any]]] = []
        seen_ids: set[str] = set()

        for rerank_score, vector_score, chunk in [*exact_candidates, *scored_candidates]:
            chunk_id = chunk.get("id") or f"{chunk.get('type')}::{chunk.get('doc_code')}::{chunk.get('article_num')}"
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            merged.append((rerank_score, vector_score, chunk))

        return merged

    def _rerank_score(
        self,
        query: str,
        query_tokens: List[str],
        vector_score: float,
        chunk: Dict[str, Any],
        preferred_type: Optional[str],
        ref_article_num: Optional[int],
    ) -> float:
        title_text = str(chunk.get("article_title", "")).lower()
        text_for_match = " ".join(
            [
                title_text,
                str(chunk.get("chapter_title", "")),
                str(chunk.get("content", ""))[:1800],
            ]
        ).lower()

        chunk_tokens = set(self._tokenize(text_for_match))
        title_tokens = set(self._tokenize(title_text))

        lexical_score = 0.0
        if query_tokens:
            overlap = sum(1 for t in query_tokens if t in chunk_tokens)
            lexical_score = overlap / max(len(query_tokens), 1)

        title_overlap_score = 0.0
        if query_tokens and title_tokens:
            title_overlap = sum(1 for t in query_tokens if t in title_tokens)
            title_overlap_score = title_overlap / max(len(query_tokens), 1)

        phrase_bonus = 0.0
        for phrase in (
            "giấy phép hành nghề",
            "gia hạn giấy phép",
            "giấy phép hoạt động",
            "người bệnh",
            "quyền của người bệnh",
            "hành vi bị nghiêm cấm",
            "cấp cứu",
        ):
            if phrase in query and phrase in text_for_match:
                phrase_bonus += 0.035

        if "người bệnh" in query:
            if "người bệnh" in title_text:
                phrase_bonus += 0.08
            if "cơ sở" in title_text and "người bệnh" not in title_text:
                phrase_bonus -= 0.15

        if "quyền" in query:
            if "quyền" in title_text:
                phrase_bonus += 0.12
            if "nghĩa vụ" in title_text:
                phrase_bonus -= 0.1

        if "nghĩa vụ" in query:
            if "nghĩa vụ" in title_text:
                phrase_bonus += 0.12
            if "quyền" in title_text:
                phrase_bonus -= 0.08

        phrase_bonus = max(-0.16, min(phrase_bonus, 0.16))

        title_bonus = 0.18 * title_overlap_score

        article_bonus = 0.0
        if ref_article_num is not None and chunk.get("article_num") == ref_article_num:
            article_bonus = 0.25

        source_bonus = 0.0
        if preferred_type and chunk.get("type") == preferred_type:
            source_bonus = 0.08

        combined = (
            (0.7 * vector_score)
            + (0.18 * lexical_score)
            + title_bonus
            + phrase_bonus
            + article_bonus
            + source_bonus
        )
        return round(float(max(0.0, min(combined, 0.999))), 4)

    # ─────────────────────────────────────────────────────────
    # Hybrid search
    # ─────────────────────────────────────────────────────────

    def search_hybrid(
        self,
        query: str,
        top_k: int = 10,
        law_weight: float = 1,
        faq_weight: float = 0.0,
    ) -> List[RetrievalResult]:

        law_k = max(1, round(top_k * law_weight))
        faq_k = max(1, top_k - law_k)

        law_results = self.search(query, law_k * 2, filter_type="law_article")
        faq_results = self.search(query, faq_k * 2, filter_type="faq")

        for r in law_results:
            r.score *= law_weight

        for r in faq_results:
            r.score *= faq_weight

        merged = sorted(
            law_results[:law_k] + faq_results[:faq_k],
            key=lambda x: x.score,
            reverse=True
        )

        for i, r in enumerate(merged):
            r.rank = i + 1

        return merged[:top_k]

    # ─────────────────────────────────────────────────────────
    # Stats
    # ─────────────────────────────────────────────────────────

    @property
    def total_chunks(self):

        return len(self.metadata)

    @property
    def is_loaded(self):

        return self.index is not None

    # ─────────────────────────────────────────────────────────
    # Save
    # ─────────────────────────────────────────────────────────

    def _save(self):

        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(self.index_path))

        with open(self.metadata_path, "w", encoding="utf-8") as f:

            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

        logger.info(f"[FAISSRetriever] Saved index → {self.index_path}")
        logger.info(f"[FAISSRetriever] Saved metadata → {self.metadata_path}")
"""
answer_generator.py — Module sinh câu trả lời từ LLM dựa trên context đã truy xuất.
Phiên bản TỐI GIẢN: CHỈ SỬ DỤNG QWEN LOCAL qua Hugging Face Transformers.
"""
from __future__ import annotations

import re
from typing import List, Dict, Any, Optional, Iterator
from dataclasses import dataclass
from threading import Thread

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from loguru import logger

import config as cfg
from src.retrieval.retriever import RetrievalResult


# ─── Prompt Templates ────────────────────────────────────────────────────────

def _build_context_block(results: List[RetrievalResult]) -> str:
    """Tạo khối context từ các kết quả truy xuất."""
    parts = []
    # Giới hạn số chunks để tránh prompt quá dài, tăng độ tập trung của mô hình.
    for r in results[:6]:
        chunk = r.chunk
        if chunk.get("type") == "law_article":
            header = (
                f"[Nguồn: Điều {chunk.get('article_num')}. "
                f"{chunk.get('article_title', '')} - "
                f"Chương {chunk.get('chapter_num')} - "
                f"{chunk.get('chapter_title', '')}]"
            )
            body = chunk.get("content", "")[:2800]
        elif chunk.get("type") == "decree_article":
            header = (
                f"[Nguồn: Điều {chunk.get('article_num')} - Nghị định 96/2023/NĐ-CP. "
                f"{chunk.get('article_title', '')} - "
                f"Chương {chunk.get('chapter_num')} - "
                f"{chunk.get('chapter_title', '')}]"
            )
            body = chunk.get("content", "")[:2800]
        else:
            header = f"[Nguồn: Câu hỏi thường gặp - {chunk.get('id', '')}]"
            body = f"Hỏi: {chunk.get('question', '')}\nĐáp: {chunk.get('answer', '')}"

        parts.append(f"{header}\n{body}")

    return "\n\n---\n\n".join(parts)


def _build_messages(
    system_prompt: str,
    query: str,
    context: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """Tạo danh sách messages theo chuẩn chat format."""
    messages = [{"role": "system", "content": system_prompt}]

    if history:
        messages.extend(history[-6:])   # giới hạn 3 lượt hỏi đáp gần nhất

    # NẾU CÓ CONTEXT: Yêu cầu trả lời dựa trên luật
    if context.strip():
        user_content = (
            f"Dựa vào tài liệu pháp lý sau đây để trả lời câu hỏi. "
            f"Không suy diễn ngoài tài liệu và phải nêu rõ Điều + tên văn bản khi kết luận.\n\n"
            f"Không được hiển thị thẻ <think> hoặc nội dung suy luận nội bộ.\n\n"
            f"{context}\n\n"
            f"---\n\n"
            f"Câu hỏi: {query}"
        )
    # NẾU KHÔNG CÓ CONTEXT (ví dụ: chào hỏi, DB rỗng): Cứ để AI tự chat tự nhiên
    else:
        user_content = query

    messages.append({"role": "user", "content": user_content})
    return messages


# ─── Generator ───────────────────────────────────────────────────────────────

@dataclass
class GenerationResult:
    answer: str
    provider: str
    model: str
    sources: List[Dict[str, Any]]
    context_used: str

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "provider": self.provider,
            "model": self.model,
            "sources": self.sources,
        }


class AnswerGenerator:
    """Sinh câu trả lời sử dụng duy nhất model Qwen (Local)."""

    def __init__(
        self, 
        provider: Optional[str] = None,
        system_prompt: Optional[str] = None
    ):
        self.system_prompt = system_prompt or getattr(cfg, "SYSTEM_PROMPT", "Bạn là trợ lý AI.")
        self.provider = provider or getattr(cfg, "LLM_PROVIDER", "huggingface")
        self.model_id = getattr(cfg, "LLM_MODEL", "Qwen/Qwen3-4B")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.tokenizer = None
        self.model = None
        self._init_model()
        
    def _init_model(self) -> None:
        logger.info(f"[AnswerGenerator] Đang tải {self.model_id} lên {self.device}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype="auto",       # Tự động chọn precision (fp16/bf16)
                device_map="auto",        # Tự động chia VRAM
                trust_remote_code=True
            )
            if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.model.eval()
            logger.info(f"[AnswerGenerator] Tải model {self.model_id} thành công!")
        except Exception as e:
            logger.error(f"[AnswerGenerator] Lỗi tải model: {e}")
            raise e

    # ── Public API ───────────────────────────────────────────

    def generate(
        self,
        query: str,
        retrieval_results: List[RetrievalResult],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> GenerationResult:
        """Sinh câu trả lời toàn bộ một lần."""
        context = _build_context_block(retrieval_results)
        sources = self._build_sources(retrieval_results)

        if not retrieval_results:
            return GenerationResult(
                answer=(
                    "Tôi chưa tìm thấy đủ căn cứ trong dữ liệu Luật 15/2023/QH15 và "
                    "Nghị định 96/2023/NĐ-CP để trả lời chắc chắn. "
                    "Bạn hãy nêu rõ thêm chủ đề hoặc điều khoản cần tra cứu."
                ),
                provider=self.provider,
                model=self.model_id,
                sources=[],
                context_used="",
            )

        messages = _build_messages(self.system_prompt, query, context, history)

        try:
            answer = self._sanitize_answer(self._call_qwen(messages))
            model_name = self.model_id
        except Exception as e:
            logger.warning(f"[AnswerGenerator] Sinh lỗi ({e}) — Trả về context thô.")
            answer = self._fallback_answer(context, query)
            model_name = "fallback"

        return GenerationResult(
            answer=answer,
            provider=self.provider,
            model=model_name,
            sources=sources,
            context_used=context,
        )

    def stream(
        self,
        query: str,
        retrieval_results: List[RetrievalResult],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator[str]:
        """Stream câu trả lời token-by-token ra frontend."""
        context = _build_context_block(retrieval_results)

        if not retrieval_results:
            yield (
                "Tôi chưa tìm thấy đủ căn cứ trong dữ liệu Luật 15/2023/QH15 và "
                "Nghị định 96/2023/NĐ-CP để trả lời chắc chắn."
            )
            return

        messages = _build_messages(self.system_prompt, query, context, history)
        yield from self._stream_qwen(messages)

    # ── Private: Core Generation Logic ───────────────────────

    def _call_qwen(self, messages: List[Dict]) -> str:
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=1500,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Chỉ lấy phần câu trả lời sinh ra (cắt bỏ phần prompt)
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        answer = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return answer.strip()

    def _stream_qwen(self, messages: List[Dict]) -> Iterator[str]:
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        generation_kwargs = dict(
            model_inputs,
            streamer=streamer,
            max_new_tokens=2000,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id
        )

        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        for new_text in streamer:
            yield new_text

    # ── Private: Utils ───────────────────────────────────────

    @staticmethod
    def _fallback_answer(context: str, query: str) -> str:
        if not context:
            return "Xin lỗi, hiện tại tôi không thể kết nối để lấy thông tin. Xin vui lòng thử lại sau."
        sections = [s.strip() for s in context.split("\n\n---\n\n") if s.strip()]
        lines = ["**Thông tin từ tài liệu:**\n"]
        for sec in sections:
            if sec.startswith("["):
                end = sec.find("]")
                if end != -1:
                    header = sec[:end+1]
                    body = sec[end+1:].strip()
                    lines.append(f"{header}\n{body}")
                    continue
            lines.append(sec)
        return "\n\n".join(lines)

    @staticmethod
    def _build_sources(results: List[RetrievalResult]) -> List[Dict[str, Any]]:
        sources = []
        for r in results:
            chunk = r.chunk
            chunk_type = chunk.get("type", "")

            if chunk_type == "law_article":
                sources.append({
                    "type": "law_article",
                    "label": f"Dieu {chunk.get('article_num')}. {chunk.get('article_title', '')}",
                    "chapter": f"Chuong {chunk.get('chapter_num')} - {chunk.get('chapter_title', '')}",
                    "article_num": chunk.get("article_num"),
                    "doc_code": chunk.get("doc_code"),
                    "score": round(r.score, 3),
                    "source_url": chunk.get("source_url", ""),
                })
            elif chunk_type == "decree_article":
                sources.append({
                    "type": "decree_article",
                    "label": f"Dieu {chunk.get('article_num')}. {chunk.get('article_title', '')}",
                    "chapter": f"Chuong {chunk.get('chapter_num')} - {chunk.get('chapter_title', '')}",
                    "article_num": chunk.get("article_num"),
                    "doc_code": chunk.get("doc_code"),
                    "score": round(r.score, 3),
                    "source_url": chunk.get("source_url", ""),
                })
            elif chunk_type == "thongtu_article":
                # Thong tu 32 — Chi_Muc dac biet, hien thi theo Muc/Chi muc
                chi_muc = chunk.get("Chi_Muc", "")
                label = chi_muc if chi_muc else f"Muc {chunk.get('article_num', '')}"
                sources.append({
                    "type": "thongtu_article",
                    "label": label,
                    "chapter": f"{chunk.get('doc_name', 'TT 32/2023/TT-BYT')}",
                    "article_num": chunk.get("article_num"),
                    "doc_code": chunk.get("doc_code"),
                    "score": round(r.score, 3),
                    "source_url": chunk.get("source_url", ""),
                })
            else:
                # FAQ hoac loai khac
                sources.append({
                    "type": chunk_type or "faq",
                    "label": chunk.get("question", "")[:80] if chunk.get("question") else chunk.get("id", ""),
                    "score": round(r.score, 3),
                    "source_url": chunk.get("source_url", ""),
                })
        return sources

    @staticmethod
    def _sanitize_answer(answer: str) -> str:
        if not answer:
            return ""

        cleaned = re.sub(r"<think>[\s\S]*?</think>", "", answer, flags=re.IGNORECASE)
        cleaned = cleaned.replace("<think>", "").replace("</think>", "")

        # Chuẩn hóa trích dẫn Luật để tránh mô hình lẫn với luật cũ không có trong dữ liệu.
        cleaned = re.sub(
            r"Luật\s+Khám\s*bệnh,\s*chữa\s*bệnh\s*số\s+\d+/\d+/QH\d+",
            "Luật Khám bệnh, chữa bệnh số 15/2023/QH15",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"Luật\s+số\s+\d+/\d+/QH\d+",
            "Luật số 15/2023/QH15",
            cleaned,
            flags=re.IGNORECASE,
        )

        cleaned = cleaned.strip()
        return cleaned
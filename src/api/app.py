from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from loguru import logger

import config as cfg
from src.pipeline.rag_pipeline import RAGPipeline

# ─── App Init ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Hệ thống Q&A Luật Khám bệnh, Chữa bệnh + Nghị định 96",
    description="API tra cứu pháp lý chuyên biệt: Luật 15/2023/QH15 và Nghị định 96/2023/NĐ-CP.",
    version="1.2.0",
)

# Cấu hình CORS để Frontend gọi được API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount thư mục chứa giao diện (CSS, JS, Images)
FRONTEND_DIR = Path(__file__).parent.parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# ─── Singleton Pipeline ──────────────────────────────────────────────────────

_pipeline: Optional[RAGPipeline] = None

def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        logger.info("[API] Đang khởi tạo RAG pipeline (vui lòng đợi)...")
        _pipeline = RAGPipeline.from_config()
    return _pipeline


def _load_metadata() -> List[Dict[str, Any]]:
    if not cfg.METADATA_FILE.exists():
        raise HTTPException(503, "Dữ liệu chưa được khởi tạo.")
    with open(cfg.METADATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_filter_type(filter_type: Optional[str]) -> str:
    value = (filter_type or "all").strip().lower()
    if value in ("all", "mixed", "legal"):
        return "law_article,decree_article"
    if value in ("law", "law_article", "luat"):
        return "law_article"
    if value in ("decree", "decree_article", "nd96", "nghidinh"):
        return "decree_article"
    if value in ("thongtu", "thongtu_article", "tt32", "tt_32"):
        return "thongtu_article"
    return value

# ─── Schemas (Định nghĩa kiểu dữ liệu cho Request/Response) ──────────────────

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000, description="Câu hỏi người dùng")
    history: Optional[List[Dict[str, str]]] = Field(default=None, description="Lịch sử chat")
    filter_type: Optional[str] = Field(default="all", description="all | law | decree")
    top_k: Optional[int] = Field(default=None, ge=1, le=20)

class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    retrieval_count: int
    provider: str
    model: str
    duration_ms: int

# ─── Routes chính ────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_frontend():
    """Phục vụ trang chủ index.html."""
    index_html = FRONTEND_DIR / "index.html"
    if index_html.exists():
        return HTMLResponse(content=index_html.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Lỗi: Không tìm thấy thư mục frontend/index.html</h1>")

@app.get("/health", summary="Kiểm tra sức khỏe hệ thống")
async def health():
    pipeline = get_pipeline()
    total_docs = pipeline.retriever.index.ntotal if pipeline.retriever.is_loaded else 0
    return {
        "status": "ok" if pipeline.retriever.is_loaded else "down",
        "total_documents": total_docs,
        "device": "cuda" if cfg.DEVICE == "cuda" else "cpu",
        "stats": {"total_chunks": total_docs},
    }

@app.post("/chat", response_model=ChatResponse, summary="Hỏi đáp Luật (Non-streaming)")
async def chat(req: ChatRequest):
    pipeline = get_pipeline()

    logger.info(f"❓ Câu hỏi: {req.question}")

    resolved_filter = _resolve_filter_type(req.filter_type)

    # Ghi đè top_k nếu người dùng yêu cầu riêng
    original_top_k = pipeline.top_k
    if req.top_k:
        pipeline.top_k = req.top_k

    # Thực hiện truy vấn
    result = pipeline.query(
        question=req.question,
        history=req.history,
        filter_type=resolved_filter,
    )

    # Khôi phục top_k cũ
    pipeline.top_k = original_top_k

    # LOG CHI TIẾT RA TERMINAL ĐỂ DEBUG
    sources = result.get("sources", [])
    if not sources:
        logger.warning("⚠️ Cảnh báo: Không tìm thấy đoạn luật nào khớp!")
    else:
        logger.info(f"📚 Đã tìm thấy {len(sources)} nguồn tham chiếu:")
        for i, s in enumerate(sources):
            logger.info(f"   [{i+1}] {s.get('label')} | Score: {s.get('score'):.4f}")

    return ChatResponse(**result)

@app.get("/chat/stream", summary="Stream câu trả lời (SSE)")
async def chat_stream(
    question: str = Query(..., min_length=3),
    filter_type: Optional[str] = Query("all", description="all | law | decree | thongtu"),
):
    """API cho phép hiển thị chữ chạy từng từ giống ChatGPT."""
    pipeline = get_pipeline()
    resolved_filter = _resolve_filter_type(filter_type)

    def event_generator():
        # stream_query hiện mặc định law+decree, ở đây giữ đồng bộ theo filter truyền vào
        result = pipeline.query(question=question, filter_type=resolved_filter)
        for token in result["answer"]:
            yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

# ─── Routes quản lý tài liệu (Danh sách điều luật) ───────────────────────────

@app.get("/articles", summary="Lấy danh sách các điều luật")
async def list_articles(
    source: Optional[str] = Query("all", description="all | law | decree | thongtu"),
    chapter: Optional[str] = Query(None, description="Lọc theo chương số (VD: I, II)"),
    search: Optional[str] = Query(None, description="Tìm từ khóa trong tên điều")
):
    all_chunks = _load_metadata()

    src = (source or "all").strip().lower()
    article_chunks = [
        c for c in all_chunks
        if c.get("type") in ("law_article", "decree_article", "thongtu_article")
    ]

    if src == "law":
        article_chunks = [c for c in article_chunks if c.get("type") == "law_article"]
    elif src == "decree":
        article_chunks = [c for c in article_chunks if c.get("type") == "decree_article"]
    elif src == "thongtu":
        article_chunks = [c for c in article_chunks if c.get("type") == "thongtu_article"]

    if chapter:
        article_chunks = [c for c in article_chunks if c.get("chapter_num") == chapter.upper()]

    if search:
        s_lower = search.lower()
        article_chunks = [
            c for c in article_chunks
            if s_lower in c.get("article_title", "").lower()
            or s_lower in c.get("content", "").lower()
        ]

    summaries = [
        {
            "id": c.get("id"),
            "type": c.get("type"),
            "doc_code": c.get("doc_code"),
            "doc_name": c.get("doc_name"),
            "article_num": c.get("article_num"),
            "article_title": c.get("article_title"),
            "chapter_num": c.get("chapter_num"),
            "chapter_title": c.get("chapter_title"),
            "section_title": c.get("section_title"),
            "content_preview": c.get("content", "")[:200] + "...",
            "keywords": c.get("keywords", []),
        }
        for c in article_chunks
    ]
    summaries.sort(key=lambda x: (x.get("doc_code") or "", x.get("article_num") or 0))
    return {"total": len(summaries), "articles": summaries}

@app.get("/articles/{article_num}", summary="Xem chi tiết một điều luật")
async def get_article(article_num: int, source: str = Query("law", description="law | decree")):
    data = _load_metadata()

    source_type = "law_article" if source == "law" else "decree_article"
    article = next((c for c in data if c.get("type") == source_type and c.get("article_num") == article_num), None)
    if not article:
        raise HTTPException(404, f"Không tìm thấy Điều {article_num}")
    return article


@app.get("/articles/{source}/{article_num}", summary="Xem chi tiết một điều theo nguồn")
async def get_article_by_source(source: str, article_num: int):
    data = _load_metadata()
    src = source.strip().lower()
    if src in ("law", "law_2023"):
        source_type = "law_article"
    elif src in ("decree", "decree_96_2023"):
        source_type = "decree_article"
    elif src in ("thongtu", "tt32", "thongtu_32"):
        source_type = "thongtu_article"
    else:
        source_type = "law_article"
    article = next((c for c in data if c.get("type") == source_type and c.get("article_num") == article_num), None)
    if not article:
        raise HTTPException(404, f"Không tìm thấy Điều {article_num} ({source})")
    return article

@app.get("/faqs", summary="Danh sách FAQ")
async def list_faqs():
    faq_path = cfg.PROCESSED_DIR / "faq_chunks.json"
    if not faq_path.exists():
        return {"total": 0, "faqs": []}

    with open(faq_path, "r", encoding="utf-8") as f:
        faqs = json.load(f)

    summaries = [
        {
            "id": f.get("id"),
            "question": f.get("question", ""),
            "answer_preview": (f.get("answer", "")[:280] + "...") if len(f.get("answer", "")) > 280 else f.get("answer", ""),
            "source_url": f.get("source_url", ""),
        }
        for f in faqs
    ]
    return {"total": len(summaries), "faqs": summaries}

@app.get("/stats", summary="Thống kê dữ liệu")
async def dataset_stats():
    if not cfg.METADATA_FILE.exists():
        return {"error": "Chưa có dữ liệu"}

    with open(cfg.METADATA_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    law_chunks = [c for c in data if c.get("type") == "law_article"]
    decree_chunks = [c for c in data if c.get("type") == "decree_article"]
    thongtu_chunks = [c for c in data if c.get("type") == "thongtu_article"]

    chapters = {"law": {}, "decree": {}, "thongtu": {}}
    for c in law_chunks:
        key = f"Chương {c.get('chapter_num')}: {c.get('chapter_title')}"
        chapters["law"][key] = chapters["law"].get(key, 0) + 1
    for c in decree_chunks:
        key = f"Chương {c.get('chapter_num')}: {c.get('chapter_title')}"
        chapters["decree"][key] = chapters["decree"].get(key, 0) + 1
    for c in thongtu_chunks:
        key = f"{c.get('chapter_num')}: {c.get('chapter_title')}"
        chapters["thongtu"][key] = chapters["thongtu"].get(key, 0) + 1

    faq_count = 0
    faq_path = cfg.PROCESSED_DIR / "faq_chunks.json"
    if faq_path.exists():
        with open(faq_path, "r", encoding="utf-8") as f:
            faq_count = len(json.load(f))

    doc_sources = [
        {"name": "Luật 15/2023/QH15", "count": len(law_chunks)},
        {"name": "Nghị định 96/2023/NĐ-CP", "count": len(decree_chunks)},
        {"name": "Thông tư 32/2023/TT-BYT", "count": len(thongtu_chunks)},
        {"name": "FAQ - Câu hỏi thường gặp", "count": faq_count},
    ]

    return {
        "total_chunks": len(data),
        "law_articles": len(law_chunks),
        "decree_articles": len(decree_chunks),
        "thongtu_entries": len(thongtu_chunks),
        "faq_entries": faq_count,
        "chapters": chapters,
        "law_source": "Luật Khám bệnh, chữa bệnh số 15/2023/QH15",
        "decree_source": "Nghị định 96/2023/NĐ-CP",
        "thongtu_source": "Thông tư 32/2023/TT-BYT",
        "faq_source": "CacCauHoiThuongGap.txt",
        "doc_sources": doc_sources,
        "source": "Luật 15/2023 + Nghị định 96/2023 + Thông tư 32/2023",
    }
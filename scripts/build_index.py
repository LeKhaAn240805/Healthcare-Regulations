import sys
import json
import time
import importlib
from pathlib import Path

# ─── PYTHONPATH setup ────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from rich.console import Console
from rich.panel import Panel
from loguru import logger

import config as cfg
from src.data_processing.text_chunker import LawTextChunker
from src.data_processing.faq_parser import FAQParser
from src.retrieval.retriever import FAISSRetriever

console = Console()

# ─── Logic nạp Embedder thông minh ───────────────────────────────────────────
def load_embedder():
    try:
        module_path, class_name = cfg.EMBEDDER_CLASS.rsplit(".", 1)
        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)

        # TRUYỀN THAM SỐ VÀO ĐÂY:
        embedder = cls(model_name=cfg.EMBEDDING_MODEL_NAME) 
        
        logger.info(f"✅ [Embedder] Loaded: {cfg.EMBEDDING_MODEL_NAME}")
        return embedder
    except Exception as e:
        console.print(f"[red]❌ Lỗi khởi tạo: {e}[/red]")
        sys.exit(1)

# ─── Main Process ────────────────────────────────────────────────────────────
def main():
    t_start = time.time()

    console.print(
        Panel.fit(
            "[bold blue]Xây dựng FAISS Index[/bold blue]\n"
            "Hệ thống Q&A Luật Khám bệnh, Chữa bệnh 2023",
            border_style="blue",
        )
    )

    # ── 0. Chuẩn bị ──────────────────────────────────────────
    cfg.ensure_dirs()
    if not cfg.LAW_FILE.exists():
        console.print(f"[red]❌ Không tìm thấy file luật tại: {cfg.LAW_FILE}[/red]")
        sys.exit(1)
    if not cfg.DECREE_FILE.exists():
        console.print(f"[red]❌ Không tìm thấy file nghị định tại: {cfg.DECREE_FILE}[/red]")
        sys.exit(1)

    # ── 1. Parse Luật ───────────────────────────────────────────
    console.print("\n[bold]Bước 1: Phân tích toàn văn Luật...[/bold]")
    chunker = LawTextChunker(
        cfg.LAW_FILE,
        doc_code="law_2023",
        chunk_type="law_article",
        doc_name="Luật Khám bệnh, chữa bệnh số 15/2023/QH15",
        source="Luật 15/2023/QH15 - Luật Khám bệnh, Chữa bệnh",
        source_url="https://thuvienphapluat.vn/van-ban/The-thao-Y-te/Luat-15-2023-QH15-kham-benh-chua-benh-372143.aspx",
    )
    law_chunks = chunker.parse()
    law_dicts = [c.to_dict() for c in law_chunks]
    
    # Lưu bản copy law_chunks để tiện tra cứu sau này
    with open(cfg.PROCESSED_DIR / "law_chunks.json", "w", encoding="utf-8") as f:
        json.dump(law_dicts, f, ensure_ascii=False, indent=2)
    console.print(f"  ✅ Đã xử lý [green]{len(law_dicts)}[/green] điều của Luật.")

    # ── 2. Parse Nghị định 96/2023/NĐ-CP ───────────────────────
    console.print("\n[bold]Bước 2: Phân tích Nghị định 96/2023/NĐ-CP...[/bold]")
    decree_chunker = LawTextChunker(
        cfg.DECREE_FILE,
        doc_code="decree_96_2023",
        chunk_type="decree_article",
        doc_name="Nghị định 96/2023/NĐ-CP",
        source="Nghị định 96/2023/NĐ-CP - Quy định chi tiết một số điều của Luật Khám bệnh, chữa bệnh",
        source_url="https://thuvienphapluat.vn/van-ban/The-thao-Y-te/Nghi-dinh-96-2023-ND-CP-huong-dan-Luat-Kham-benh-chua-benh-588750.aspx",
    )
    decree_chunks = decree_chunker.parse()
    decree_dicts = [c.to_dict() for c in decree_chunks]

    with open(cfg.PROCESSED_DIR / "decree_chunks.json", "w", encoding="utf-8") as f:
        json.dump(decree_dicts, f, ensure_ascii=False, indent=2)
    console.print(f"  ✅ Đã xử lý [green]{len(decree_dicts)}[/green] điều của Nghị định 96.")

    # ── 3. Parse FAQ (chỉ để hiển thị, không đưa vào index pháp lý) ──
    faq_dicts = []
    if cfg.FAQ_FILE.exists():
        console.print("\n[bold]Bước 3: Phân tích FAQ (Lưu trữ metadata)...[/bold]")
        parser = FAQParser(cfg.FAQ_FILE)
        faq_chunks = parser.parse()
        faq_dicts = [f.to_dict() for f in faq_chunks]
        
        with open(cfg.PROCESSED_DIR / "faq_chunks.json", "w", encoding="utf-8") as f:
            json.dump(faq_dicts, f, ensure_ascii=False, indent=2)
        console.print(f"  ✅ Đã parse [green]{len(faq_dicts)}[/green] câu FAQ.")
    else:
        console.print("\n[yellow]Bước 3: Bỏ qua FAQ (Không tìm thấy file)[/yellow]")

    # ── 3. Chuẩn bị dữ liệu cho Index ─────────────────────────
    # Index pháp lý chính xác gồm Luật + Nghị định
    all_chunks = law_dicts + decree_dicts
    console.print(f"\n[bold]Tổng số chunks sẽ đưa vào FAISS:[/bold] [cyan]{len(all_chunks)}[/cyan]")

    # ── 4. Tải Model & Build Index ────────────────────────────
    console.print("\n[bold]Bước 4: Tải Embedding Model & Tạo Index...[/bold]")
    embedder = load_embedder()
    
    retriever = FAISSRetriever(
        embedder=embedder,
        index_path=cfg.FAISS_INDEX_FILE,
        metadata_path=cfg.METADATA_FILE,
    )

    # Thực hiện build index
    retriever.build_index(all_chunks, show_progress=True)
    
    console.print("  ✅ FAISS index đã được tạo thành công.")
    console.print(f"  📁 File Index: [white]{cfg.FAISS_INDEX_FILE}[/white]")
    console.print(f"  📁 File Metadata: [white]{cfg.METADATA_FILE}[/white]")

    # ── 5. Kiểm tra nhanh (Sanity Check) ──────────────────────
    console.print("\n[bold]Bước 5: Kiểm tra truy xuất (Test)...[/bold]")
    test_queries = [
        "giấy phép hành nghề có thời hạn bao lâu?",
        "hồ sơ gia hạn giấy phép hành nghề gồm những gì theo nghị định 96?",
        "người bệnh có quyền gì?",
    ]

    for q in test_queries:
        results = retriever.search(q, top_k=10)
        if results:
            res = results[0]
            console.print(f"  Q: '{q}' -> [green]Khớp: {res.source_label}[/green] (Score: {res.score:.3f})")

    # ── Kết thúc ──────────────────────────────────────────────
    elapsed = time.time() - t_start
    console.print(
        Panel.fit(
            f"[bold green]✅ HOÀN THÀNH![/bold green]\n"
            f"Thời gian: {elapsed:.1f}s\n"
            f"Index hiện tại chứa: Luật 15/2023 + Nghị định 96/2023 (không trộn FAQ).",
            border_style="green",
        )
    )

if __name__ == "__main__":
    # Cấu hình log gọn gàng
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<cyan>{time:HH:mm:ss}</cyan> | <level>{message}</level>")
    main()
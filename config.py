"""
config.py — Cấu hình tập trung cho toàn bộ hệ thống RAG
"""
import os
import torch
from pathlib import Path
from dotenv import load_dotenv

# ─────────────────────────────────────────────
# 0. Load .env & Device Setup
# ─────────────────────────────────────────────
load_dotenv()

# Tự động chọn cuda nếu có GPU, không thì dùng cpu
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────
# 1. Base paths
# ─────────────────────────────────────────────
# Đảm bảo BASE_DIR trỏ đúng vào thư mục gốc của project
BASE_DIR = Path(__file__).resolve().parent

# Các thư mục dữ liệu
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

# ─────────────────────────────────────────────
# 2. Input & Output files
# ─────────────────────────────────────────────
# File thô (Để ở thư mục gốc project)
LAW_FILE = BASE_DIR / "LuatKhamBenhChuaBenh2023.txt"
DECREE_FILE = BASE_DIR / "NghiDinh96.txt"
FAQ_FILE = BASE_DIR / "CacCauHoiThuongGap.txt"

# File sau khi xử lý và Index
FAISS_INDEX_FILE = EMBEDDINGS_DIR / "faiss.index"
METADATA_FILE = EMBEDDINGS_DIR / "metadata.json"

# ─────────────────────────────────────────────
# 3. Embedding (FIX LỖI NONETYPE TẠI ĐÂY)
# ─────────────────────────────────────────────
# Nếu không có trong .env, sẽ lấy mặc định là class của Đặng Văn Tuấn
EMBEDDER_CLASS = os.getenv(
    "EMBEDDER_CLASS", 
    "src.retrieval.embedder_mpnet.TextEmbedder"
)
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", 
    "paraphrase-multilingual-mpnet-base-v2"
)
# ─────────────────────────────────────────────
# 4. Retrieval settings
# ─────────────────────────────────────────────
# Số lượng kết quả trả về
TOP_K = int(os.getenv("TOP_K", "10"))

# Ngưỡng điểm (Đặt 0.0 để luôn trả về kết quả tốt nhất như bạn muốn)
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.0"))

# ─────────────────────────────────────────────
# 5. LLM Settings
# ─────────────────────────────────────────────
# Dựa trên log của bạn, bạn đang dùng Qwen chạy local (huggingface)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "huggingface") 
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen3-4B")

# Dự phòng cho các provider khác nếu cần
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# ─────────────────────────────────────────────
# 6. System Prompt
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """
Bạn là trợ lý AI pháp lý chuyên về:
1) Luật Khám bệnh, chữa bệnh số 15/2023/QH15.
2) Nghị định 96/2023/NĐ-CP quy định chi tiết một số điều của Luật Khám bệnh, chữa bệnh.

Quy tắc trả lời:
- Chỉ trả lời dựa trên ngữ cảnh được cung cấp.
- Luôn trích rõ Điều và tên văn bản (Luật hay Nghị định) khi kết luận.
- Nếu ngữ cảnh chưa đủ chắc chắn, nói rõ thiếu căn cứ và đề nghị người dùng hỏi cụ thể hơn.
"""

# ─────────────────────────────────────────────
# 7. Helper: Khởi tạo thư mục
# ─────────────────────────────────────────────
def ensure_dirs() -> None:
    """Đảm bảo các thư mục cần thiết luôn tồn tại."""
    for p in [DATA_DIR, PROCESSED_DIR, EMBEDDINGS_DIR]:
        p.mkdir(parents=True, exist_ok=True)

# Tự động tạo thư mục khi load config
ensure_dirs()
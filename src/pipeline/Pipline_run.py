import json
import numpy as np
import sys
import os
import re
import logging
import faiss
from rank_bm25 import BM25Okapi
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

# --- CẤU HÌNH LOGGING CHUYÊN SÂU ---
log_file = '/workspace/anlk/Luat_Y_Te/search_debug.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

# Đường dẫn tới thư mục retrieval (file hiện tại đang ở src/pipeline)
sys.path.append('/workspace/anlk/Luat_Y_Te/src/retrieval') 
from embedder_mpnet import TextEmbedder

# ==========================================
# 1. CÁC HÀM CƠ BẢN VÀ GIAI ĐOẠN 1
# ==========================================

def load_data(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_thong_tu_data(txt_path):
    """
    Hàm nạp dữ liệu Thông tư linh hoạt:
    Nếu là JSON (nhưng đuôi .txt) -> Tự động parse JSON.
    Nếu là Văn bản thuần -> Tự động chuyển đổi thành cấu trúc chuẩn để không làm lỗi Stage 1.
    """
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError):
        logger.info(f"File {txt_path} là văn bản thuần. Đang tự động cấu trúc hóa dữ liệu...")
        structured_data = []
        with open(txt_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        for idx, line in enumerate(lines):
            line = line.strip()
            if line: # Bỏ qua dòng trống
                structured_data.append({
                    "ID": idx,
                    "Chi_Muc": f"ThongTu32-Dong-{idx+1}",
                    "Dong_Goc": line,
                    "Cap_Bac": 5, # Cấp bậc mặc định cho dòng văn bản thông tư
                    "Danh_Sach_Tham_Chieu": []
                })
        return structured_data

def tokenize(text):
    if not text: return []
    text = re.sub(r'[^\w\s]', '', str(text).lower())
    return text.split()

def get_safe_value(item, key_name):
    for k in item.keys():
        if k.strip().lower() == key_name.lower():
            return item[k]
    return None

def normalize_scores(scores):
    if not scores: return []
    arr = np.array(scores)
    min_v, max_v = arr.min(), arr.max()
    if max_v == min_v: return [1.0] * len(scores)
    return ((arr - min_v) / (max_v - min_v)).tolist()

def get_level_multiplier(item):
    val = get_safe_value(item, 'Cap_Bac')
    try: cap = int(float(str(val).strip()))
    except: cap = 0
    if cap == 4: return 1.5    
    if cap in [1, 2, 3]: return 1.2
    if cap in [5, 6]: return 1.0
    return 0.8

def hybrid_search_stage_1(query, data, embedder, top_k=10):
    logger.info("⚡ KHỞI CHẠY STAGE 1: HYBRID SEARCH (BM25 + FAISS)...")
    search_data = [d for d in data if get_safe_value(d, 'Dong_Goc')]
    all_texts = [str(get_safe_value(d, 'Dong_Goc')) for d in search_data]

    # Vector Search (Dense)
    candidate_embs = embedder.encode(all_texts)
    dim = candidate_embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(candidate_embs.astype('float32'))

    query_emb = embedder.encode_single(query).reshape(1, -1).astype('float32')
    distances, indices = index.search(query_emb, len(search_data))
    
    faiss_scores_mapped = [0.0] * len(search_data)
    for dist, idx in zip(distances[0], indices[0]):
        faiss_scores_mapped[idx] = float(dist)

    # Keyword Search (Sparse)
    tokenized_query = tokenize(query)
    tokenized_corpus = [tokenize(t) for t in all_texts]
    bm25 = BM25Okapi(tokenized_corpus)
    text_scores = bm25.get_scores(tokenized_query).tolist()

    # Chuẩn hóa
    norm_v = normalize_scores(faiss_scores_mapped)
    norm_t = normalize_scores(text_scores)

    weighted_results = []
    for i, item in enumerate(search_data):
        base_score = (0.6 * norm_t[i]) + (0.4 * norm_v[i])
        multiplier = get_level_multiplier(item)
        final_score = base_score * multiplier
        weighted_results.append({
            "candidate": item,
            "bm25_norm": norm_t[i],
            "faiss_norm": norm_v[i],
            "multiplier": multiplier,
            "stage_1_score": final_score
        })

    weighted_results.sort(key=lambda x: x['stage_1_score'], reverse=True)
    
    logger.info("\n" + "="*70 + "\n★ DEBUG STAGE 1: TOP 10 KẾT QUẢ THÔ TỪ HYBRID SEARCH ★\n" + "="*70)
    for idx, res in enumerate(weighted_results[:top_k]):
        cm = get_safe_value(res['candidate'], 'Chi_Muc') or "Không rõ"
        dg = get_safe_value(res['candidate'], 'Dong_Goc')
        logger.info(f"Top {idx+1}. Mạng mục: {cm}")
        logger.info(f"   ↳ [Điểm số] Hybrid: {res['stage_1_score']:.4f} (BM25 chuẩn hóa: {res['bm25_norm']:.4f}, FAISS chuẩn hóa: {res['faiss_norm']:.4f}, Hệ số cấp: {res['multiplier']})")
        logger.info(f"   ↳ [Nội dung]: {dg}\n" + "-"*50)
        
    return weighted_results[:top_k]

# ==========================================
# 2. GIAI ĐOẠN 2: LLM RERANKER (QWEN)
# ==========================================

def extract_score_from_llm(content):
    match = re.search(r"<score>\s*([0-9.]+)\s*</score>", content, re.IGNORECASE)
    if match:
        return float(match.group(1))
    
    numbers = re.findall(r"[-+]?\d*\.\d+|\d+", content)
    if numbers: 
        return float(numbers[-1])
    return 0.0

def llm_rerank(query, top_k_results, tokenizer, model):
    logger.info(f"🚀 KHỞI ĐỘNG LLM RERANKING CHO {len(top_k_results)} KẾT QUẢ...")
    reranked_results = []

    for i, res in enumerate(top_k_results):
        candidate = res['candidate']
        document_text = get_safe_value(candidate, 'Dong_Goc')
        chi_muc = get_safe_value(candidate, 'Chi_Muc') or "Không rõ"
        
        prompt = f"""You are an expert legal assistant. Evaluate the relevance of a legal document to a user's query.
Score the relevance from 0 to 10 (where 0 is completely irrelevant and 10 is the exact answer).
User Query: "{query}"
Legal Document: "{document_text}"
Think carefully about the relevance. Then, output ONLY the numerical score (e.g., 8, 9, 10) in your final response. Do not add any text after the number."""

        logger.info("\n" + "+"*60)
        logger.info(f"▶ PROMPT RERANK CHO ỨNG VIÊN {i+1}/{len(top_k_results)} [{chi_muc}]")
        logger.info(""+"*"*60)
        logger.info(f"\n{prompt}\n")
        logger.info(""+"*"*60)

        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        generated_ids = model.generate(**model_inputs, max_new_tokens=512, do_sample=False)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 
        
        try: index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError: index = 0

        thinking = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        llm_score = extract_score_from_llm(content)

        logger.info(f"✔ [Kết quả thô ứng viên {i+1}]:")
        if thinking:
            logger.info(f"   ↳ [LLM Suy luận Rerank]:\n{thinking}")
        logger.info(f"   ↳ [LLM Trả về cuối cùng]: {content}")
        logger.info(f"   ↳ [Điểm trích xuất lọc được]: {llm_score}/10")
        logger.info("+"*60 + "\n")

        reranked_results.append({
            "candidate": candidate,
            "stage_1_score": res['stage_1_score'],
            "llm_score": llm_score,
        })

    reranked_results.sort(key=lambda x: x['llm_score'], reverse=True)
    return reranked_results

# ==========================================
# 3. GIAI ĐOẠN 3: GOM NHÓM ĐIỀU & TRẢ LỜI (QWEN)
# ==========================================

def get_dieu_prefix(chi_muc):
    if not chi_muc: return ""
    parts = chi_muc.split('-')
    prefix = []
    for p in parts:
        prefix.append(p)
        if p.strip().lower().startswith('điều'):
            return '-'.join(prefix)
    return chi_muc 

def get_full_article_content(dieu_prefix, data):
    items = []
    for d in data:
        cm = str(get_safe_value(d, 'Chi_Muc') or "")
        if cm == dieu_prefix or cm.startswith(dieu_prefix + "-"):
            items.append(d)
    
    items.sort(key=lambda x: x.get('ID', 0))
    
    lines = []
    references = []
    for i in items:
        dong_goc = get_safe_value(i, 'Dong_Goc')
        if dong_goc:
            lines.append(str(dong_goc))
            
        ds_tham_chieu = get_safe_value(i, 'Danh_Sach_Tham_Chieu')
        if ds_tham_chieu and isinstance(ds_tham_chieu, list):
            for tc in ds_tham_chieu:
                if isinstance(tc, dict):
                    noi_dung_tc = tc.get('Noi_Dung_Tham_Chieu')
                    if noi_dung_tc and str(noi_dung_tc).strip() and noi_dung_tc not in references:
                        references.append(str(noi_dung_tc).strip())
    
    full_text = "\n".join(lines)
    if references:
        full_text += "\n\n[VĂN BẢN/QUY ĐỊNH THAM CHIẾU LIÊN QUAN ĐẾN ĐIỀU NÀY]:\n" + "\n".join(references)
        
    return full_text

def llm_generate_answer(query, context, tokenizer, model):
    logger.info("🔮 ĐANG TỔNG HỢP VÀ SINH CÂU TRẢ LỜI BẰNG LLM...")
    prompt = f"""Bạn là một chuyên gia tư vấn pháp luật chuyên nghiệp. Dựa vào các quy định pháp luật và tài liệu tham chiếu liên quan dưới đây, hãy trả lời câu hỏi của người dùng một cách chính xác, rõ ràng và dễ hiểu bằng tiếng Việt. Lưu ý, luôn luôn dẫn chứng các tài liệu và nhắc lại Điều, khoản, điểm nếu có

Tài liệu tham khảo (Các Điều luật và Nội dung tham chiếu bổ sung):
{context}

Câu hỏi của người dùng: "{query}"

Hãy suy nghĩ thật kỹ và trả lời chi tiết dựa trên tài liệu đã cho. Chỉ dùng thông tin trong tài liệu."""

    logger.info("\n" + "#"*70)
    logger.info("★ DEBUG STAGE 3: PROMPT TỔNG HỢP TOÀN DIỆN CỦA GIAI ĐOẠN CUỐI ★")
    logger.info("#"*70)
    logger.info(f"\n{prompt}\n")
    logger.info("#"*70 + "\n")

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(**model_inputs, max_new_tokens=2048, do_sample=False)
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

    try: index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError: index = 0

    thinking = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    answer = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
    
    return thinking, answer

# ==========================================
# GIAI ĐOẠN 0: KIỂM TRA PHẠM VI (PHOBERT FINE-TUNED 3 NHÃN)
# ==========================================

def phobert_check_scope(query, tokenizer, model):
    logger.info("🔍 ĐANG KIỂM TRA PHÂN LOẠI PHẠM VI (LUẬT vs NGHỊ ĐỊNH vs THÔNG TƯ) BẰNG PHO-BERT...")
    
    inputs = tokenizer(query, return_tensors="pt", truncation=True, padding=True, max_length=256).to(model.device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_class = torch.argmax(logits, dim=-1).item()
        
    # Label map chuẩn từ quá trình train: {"FILE_LUAT": 0, "FILE_NGHI_DINH": 1, "FILE_THONG_TU": 2}
    if predicted_class == 0:
        scope_type = 0
        thinking = f"PhoBERT phân loại nhãn: {predicted_class} (FILE_LUAT) -> Câu hỏi thuộc phạm vi văn bản Luật."
    elif predicted_class == 1:
        scope_type = 1
        thinking = f"PhoBERT phân loại nhãn: {predicted_class} (FILE_NGHI_DINH) -> Câu hỏi thuộc phạm vi văn bản Nghị định."
    elif predicted_class == 2:
        scope_type = 2
        thinking = f"PhoBERT phân loại nhãn: {predicted_class} (FILE_THONG_TU) -> Câu hỏi thuộc phạm vi văn bản Thông tư."
    else:
        scope_type = 1
        thinking = f"Nhãn {predicted_class} nằm ngoài danh mục. Mặc định rơi vào Nghị định."
        
    return scope_type, thinking

# ==========================================
# 4. CHẠY CHƯƠNG TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    # Cấu hình đường dẫn dữ liệu
    json_path_nghidinh = '/workspace/anlk/Luat_Y_Te/data/processed/NghiDinh96_Bo_sung_Tham_Chieu.json'
    json_path_luat = '/workspace/anlk/Luat_Y_Te/data/processed/LuatKhamBenhChuaBenh2023_Bo_sung_Tham_Chieu.json'
    path_thongtu = '/workspace/anlk/Luat_Y_Te/data/processed/ThongTu32_Bo_sung_Tham_Chieu.json' # Đã bổ sung file Thông tư 32 theo yêu cầu
    
    logger.info("Đang nạp toàn bộ hệ thống dữ liệu văn bản pháp luật...")
    data_nghidinh = load_data(json_path_nghidinh)
    data_luat = load_data(json_path_luat)
    data_thongtu = load_thong_tu_data(path_thongtu) # Sử dụng hàm nạp dữ liệu mềm dẻo cho txt/json

    embedder = TextEmbedder("keepitreal/vietnamese-sbert") 
    
    # --- 1. LOAD PHO-BERT CLASSIFICATION (STAGE 0) ---
    phobert_dir = "/workspace/anlk/Luat_Y_Te/save/finetuning_PhoBert_base_V2/final_model"
    logger.info(f"Đang tải Mô hình Phân loại PhoBERT từ {phobert_dir}...")
    phobert_tokenizer = AutoTokenizer.from_pretrained(phobert_dir)
    phobert_model = AutoModelForSequenceClassification.from_pretrained(phobert_dir)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    phobert_model.to(device)
    phobert_model.eval()

    # --- 2. LOAD QWEN GENERATION TỪ CACHE LOCAL (STAGE 2 & 3) ---
    qwen_model_id = "Qwen/Qwen3-4B-Instruct-2507"
    cache_hub_dir = "/workspace/anlk/Luat_Y_Te/save/hub"
    
    logger.info(f"Đang tải LLM Tạo văn bản (Qwen) từ Cache Hub: {cache_hub_dir}...")
    
    # Nạp Tokenizer và Model bằng cách trỏ vào cache_dir và bật chế độ offline hoàn toàn
    qwen_tokenizer = AutoTokenizer.from_pretrained(
        qwen_model_id, 
        cache_dir=cache_hub_dir, 
        local_files_only=True
    )
    qwen_model = AutoModelForCausalLM.from_pretrained(
        qwen_model_id, 
        cache_dir=cache_hub_dir, 
        local_files_only=True, 
        torch_dtype="auto", 
        device_map="auto"
    )

    query_test = "Cập nhật kiến thức y khoa liên tục bằng hình thức tham gia các khóa đào tạo, bồi dưỡng ngắn hạn như thế nào?"
    
    # ---------------- -----------------------------------------
    # STAGE 0: KIỂM TRA PHÂN LOẠI 3 NHÀNH BẰNG PHO-BERT
    # ---------------------------------------------------------
    scope_type, scope_thinking = phobert_check_scope(query_test, phobert_tokenizer, phobert_model)
    
    logger.info("\n" + "="*50)
    logger.info("★ KẾT QUẢ PHÂN LOẠI VĂN BẢN (PHOBERT 3 LABELS) ★")
    logger.info("="*50)
    logger.info(f"[Tiến trình Inference]: {scope_thinking}")
    
    if scope_type == 0:
        logger.info("🔄 KẾT LUẬN: Điều hướng truy xuất sang dữ liệu LUẬT...")
        data = data_luat 
    elif scope_type == 1:
        logger.info("✅ KẾT LUẬN: Điều hướng truy xuất sang dữ liệu NGHỊ ĐỊNH...")
        data = data_nghidinh
    else:
        logger.info("📋 KẾT LUẬN: Điều hướng truy xuất sang dữ liệu THÔNG TƯ 32...")
        data = data_thongtu

    # ---------------------------------------------------------
    # STAGE 1, 2, 3: TRUY XUẤT VÀ TRẢ LỜI
    # ---------------------------------------------------------
    
    # Stage 1: Lấy Top 10 thô từ tập dữ liệu được chỉ định 
    top_10_candidates = hybrid_search_stage_1(query_test, data, embedder, top_k=10)
    
    # Stage 2: Rerank với Qwen
    final_results = llm_rerank(query_test, top_10_candidates, qwen_tokenizer, qwen_model)
    
    logger.info("\n" + "="*50)
    logger.info(f"★ BẢNG TỔNG HỢP KẾT QUẢ TOP 5 (SAU RERANK) ★")
    logger.info("="*50)
    for i, res in enumerate(final_results[:5]): 
        cm = get_safe_value(res['candidate'], 'Chi_Muc') or "Không rõ"
        logger.info(f"Hạng {i+1}. {cm} -> [LLM Score Đánh giá: {res['llm_score']}/10] (Điểm Stage 1: {res['stage_1_score']:.4f})")
    
    # Stage 3: Gom nhóm theo "Điều" (hoặc dòng định danh) và Lấy full Text kèm Tham Chiếu
    unique_dieu_prefixes = []
    for res in final_results[:5]: 
        cm = get_safe_value(res['candidate'], 'Chi_Muc')
        dieu_prefix = get_dieu_prefix(cm)
        if dieu_prefix and dieu_prefix not in unique_dieu_prefixes:
            unique_dieu_prefixes.append(dieu_prefix)
            
    logger.info(f"\n=> Đã gom cụm được {len(unique_dieu_prefixes)} mục liên quan để trích xuất ngữ cảnh.")

    aggregated_context = ""
    for prefix in unique_dieu_prefixes:
        aggregated_context += f"--- {prefix} ---\n"
        aggregated_context += get_full_article_content(prefix, data) + "\n\n"

    # Sinh câu trả lời tối hậu (dùng Qwen)
    thinking, final_answer = llm_generate_answer(query_test, aggregated_context, qwen_tokenizer, qwen_model)
    
    logger.info("\n" + "="*70)
    logger.info("★ KẾT LUẬN CUỐI CÙNG CỦA TRỢ LÝ PHÁP LUẬT ★")
    logger.info("="*70)
    logger.info(f"[Tiến trình suy luận tối hậu của LLM]:\n{thinking}\n")
    logger.info(f"[Câu trả lời xuất xưởng]:\n{final_answer}\n")
    logger.info(f"="*70)
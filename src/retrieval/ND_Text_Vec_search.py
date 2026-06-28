import json
import numpy as np
import sys
import os
import re
import logging
import faiss
from rank_bm25 import BM25Okapi
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# --- CẤU HÌNH LOGGING ---
log_file = '/workspace/anlk/LuatYTe/search_debug.log'
logging.basicConfig(
    level=logging.INFO, # Giữ mức INFO cho sạch log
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

sys.path.append('/workspace/anlk/LuatYTe/src/retrieval') 
from embedder_mpnet import TextEmbedder

# ==========================================
# 1. CÁC HÀM CƠ BẢN VÀ GIAI ĐOẠN 1
# ==========================================

def load_data(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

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
    search_data = [d for d in data if get_safe_value(d, 'Dong_Goc')]
    all_texts = [str(get_safe_value(d, 'Dong_Goc')) for d in search_data]

    candidate_embs = embedder.encode(all_texts)
    dim = candidate_embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(candidate_embs.astype('float32'))

    query_emb = embedder.encode_single(query).reshape(1, -1).astype('float32')
    distances, indices = index.search(query_emb, len(search_data))
    
    faiss_scores_mapped = [0.0] * len(search_data)
    for dist, idx in zip(distances[0], indices[0]):
        faiss_scores_mapped[idx] = float(dist)

    tokenized_query = tokenize(query)
    tokenized_corpus = [tokenize(t) for t in all_texts]
    bm25 = BM25Okapi(tokenized_corpus)
    text_scores = bm25.get_scores(tokenized_query).tolist()

    norm_v = normalize_scores(faiss_scores_mapped)
    norm_t = normalize_scores(text_scores)

    weighted_results = []
    for i, item in enumerate(search_data):
        base_score = (0.6 * norm_t[i]) + (0.4 * norm_v[i])
        multiplier = get_level_multiplier(item)
        final_score = base_score * multiplier
        weighted_results.append({
            "candidate": item,
            "stage_1_score": final_score
        })

    weighted_results.sort(key=lambda x: x['stage_1_score'], reverse=True)
    return weighted_results[:top_k]

# ==========================================
# 2. GIAI ĐOẠN 2: LLM RERANKER
# ==========================================

def extract_score_from_llm(content):
    """Trích xuất số điểm từ thẻ <score> của LLM"""
    # 1. Tìm chính xác trong thẻ <score>...</score>
    match = re.search(r"<score>\s*([0-9.]+)\s*</score>", content, re.IGNORECASE)
    if match:
        return float(match.group(1))
    
    # 2. Fallback (dự phòng) nếu LLM quên thẻ, ta lấy số CUỐI CÙNG thay vì số đầu tiên
    numbers = re.findall(r"[-+]?\d*\.\d+|\d+", content)
    if numbers: 
        return float(numbers[-1])
    return 0.0

def llm_rerank(query, top_k_results, tokenizer, model):
    logger.info(f"KHỞI ĐỘNG LLM RERANKING CHO {len(top_k_results)} KẾT QUẢ...")
    reranked_results = []

    for i, res in enumerate(top_k_results):
        candidate = res['candidate']
        document_text = get_safe_value(candidate, 'Dong_Goc')
        
        prompt = f"""You are an expert legal assistant. Evaluate the relevance of a legal document to a user's query.
Score the relevance from 0 to 10 (where 0 is completely irrelevant and 10 is the exact answer).
User Query: "{query}"
Legal Document: "{document_text}"
Think carefully about the relevance. Then, output ONLY the numerical score (e.g., 8, 9, 10) in your final response. Do not add any text after the number."""

        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        generated_ids = model.generate(**model_inputs, max_new_tokens=512, do_sample=False)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        try: index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError: index = 0

        content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        llm_score = extract_score_from_llm(content)

        reranked_results.append({
            "candidate": candidate,
            "stage_1_score": res['stage_1_score'],
            "llm_score": llm_score,
        })

    reranked_results.sort(key=lambda x: x['llm_score'], reverse=True)
    return reranked_results

# ==========================================
# 3. GIAI ĐOẠN 3: GOM NHÓM ĐIỀU & TRẢ LỜI 
# ==========================================

def get_dieu_prefix(chi_muc):
    """Cắt lấy phần 'Chương...Mục...Điều...' từ chuỗi chỉ mục"""
    if not chi_muc: return ""
    parts = chi_muc.split('-')
    prefix = []
    for p in parts:
        prefix.append(p)
        if p.strip().lower().startswith('điều'):
            return '-'.join(prefix)
    return chi_muc # Fallback

def get_full_article_content(dieu_prefix, data):
    """Quét lại data để lấy toàn bộ nội dung của Điều đó"""
    items = []
    for d in data:
        cm = str(get_safe_value(d, 'Chi_Muc') or "")
        # Đảm bảo lấy đúng Điều (ví dụ: Điều 13, không bị nhầm vào Điều 139)
        if cm == dieu_prefix or cm.startswith(dieu_prefix + "-"):
            items.append(d)
    
    # Sắp xếp theo ID để đảm bảo thứ tự khoản, điểm đúng với văn bản gốc
    items.sort(key=lambda x: x.get('ID', 0))
    full_text = "\n".join([str(get_safe_value(i, 'Dong_Goc')) for i in items])
    return full_text

def llm_generate_answer(query, context, tokenizer, model):
    """Gửi toàn bộ context cho Qwen để trả lời câu hỏi"""
    logger.info("ĐANG TỔNG HỢP VÀ SINH CÂU TRẢ LỜI BẰNG LLM...")
    prompt = f"""Bạn là một chuyên gia tư vấn pháp luật chuyên nghiệp. Dựa vào các quy định pháp luật dưới đây, hãy trả lời câu hỏi của người dùng một cách chính xác, rõ ràng và dễ hiểu bằng tiếng Việt.

Tài liệu tham khảo (Các Điều luật):
{context}

Câu hỏi của người dùng: "{query}"

Hãy suy nghĩ thật kỹ và trả lời chi tiết dựa trên tài liệu đã cho. Chỉ dùng thông tin trong tài liệu."""

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # Lần này cần câu trả lời dài nên max_new_tokens tăng lên
    generated_ids = model.generate(**model_inputs, max_new_tokens=2048, do_sample=False)
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

    try: index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError: index = 0

    thinking = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    answer = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
    
    return thinking, answer


# ==========================================
# 4. CHẠY CHƯƠNG TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    embedder = TextEmbedder("keepitreal/vietnamese-sbert") 
    json_path = '/workspace/anlk/LuatYTe/data/processed/extracted_full_text.json'
    data = load_data(json_path)

    model_name = "Qwen/Qwen3-8B" 
    logger.info(f"Đang tải LLM {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype="auto", device_map="auto"
    )

    # 1. Câu hỏi thử nghiệm
    query_test = "tôi có bằng tốt nghiệp trung cấp chuyên ngành y thì có đủ tiêu chí để công nhận người đủ trình độ phiên dịch trong khám bệnh hay không?"
    
    # 2. Stage 1: Lấy Top 10 thô
    top_10_candidates = hybrid_search_stage_1(query_test, data, embedder, top_k=10)
    
    # 3. Stage 2: Rerank với Qwen
    final_results = llm_rerank(query_test, top_10_candidates, tokenizer, model)
    
    # In Top 5 sau khi Rerank để dễ theo dõi
    logger.info("\n" + "="*50)
    logger.info(f"★ KẾT QUẢ TOP 5 (SAU RERANK) ★")
    logger.info("="*50)
    for i, res in enumerate(final_results[:5]): 
        cm = get_safe_value(res['candidate'], 'Chi_Muc') or "Không rõ"
        logger.info(f"Hạng {i+1}. {cm} (LLM Score: {res['llm_score']}/10)")
    
    # 4. Stage 3: Gom nhóm theo "Điều" và Lấy full Text
    unique_dieu_prefixes = []
    for res in final_results[:5]: # Chỉ xét Top 5
        cm = get_safe_value(res['candidate'], 'Chi_Muc')
        dieu_prefix = get_dieu_prefix(cm)
        if dieu_prefix and dieu_prefix not in unique_dieu_prefixes:
            unique_dieu_prefixes.append(dieu_prefix)
            
    logger.info(f"\n=> LLM Đã gom được {len(unique_dieu_prefixes)} Điều liên quan: {unique_dieu_prefixes}")

    # Ghép toàn bộ nội dung của các Điều này lại
    aggregated_context = ""
    for prefix in unique_dieu_prefixes:
        aggregated_context += f"--- {prefix} ---\n"
        aggregated_context += get_full_article_content(prefix, data) + "\n\n"

    # 5. Sinh câu trả lời cuối cùng
    thinking, final_answer = llm_generate_answer(query_test, aggregated_context, tokenizer, model)
    
    logger.info("\n" + "="*50)
    logger.info("★ CÂU TRẢ LỜI CỦA TRỢ LÝ PHÁP LUẬT ★")
    logger.info("="*50)
    logger.info(f"[Suy nghĩ của AI]:\n{thinking}\n")
    logger.info(f"[Trả lời]:\n{final_answer}\n")
logger.info(f"============================================================================================================================================================================")
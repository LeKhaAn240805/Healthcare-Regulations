import os

SAVE_DIR = "/workspace/anlk/Luat_Y_Te/save"

os.environ["HF_HOME"] = SAVE_DIR
os.environ["HUGGINGFACE_HUB_CACHE"] = f"{SAVE_DIR}/hub"
os.environ["TRANSFORMERS_CACHE"] = f"{SAVE_DIR}/transformers"
os.environ["HF_DATASETS_CACHE"] = f"{SAVE_DIR}/datasets"
os.environ["TORCH_HOME"] = f"{SAVE_DIR}/torch"

import json
import re
import sys
import logging
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# =====================================================================
# 1. CẤU HÌNH LOGGING VÀ ĐƯỜNG DẪN FILE
# =====================================================================
log_file = '/workspace/anlk/Luat_Y_Te/log/generator_local_qwen4b_split.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Đặt đúng đường dẫn 3 file dữ liệu của bạn tại đây
FILE_NGHI_DINH = "/workspace/anlk/Luat_Y_Te/data/processed/NghiDinh96_Bo_sung_Tham_Chieu.json" 
FILE_LUAT = "/workspace/anlk/Luat_Y_Te/data/processed/LuatKhamBenhChuaBenh2023_Bo_sung_Tham_Chieu.json"
FILE_THONG_TU = "/workspace/anlk/Luat_Y_Te/data/processed/ThongTu32_Bo_sung_Tham_Chieu.json" # Đã thêm Thông tư

# =====================================================================
# 2. HÀM GỘP ĐIỀU LUẬT KÈM THAM CHIẾU
# =====================================================================

def extract_dieu_key(chi_muc):
    if not chi_muc:
        return None
    parts = chi_muc.split('-')
    for i, part in enumerate(parts):
        if 'Điều' in part.strip():
            return "-".join(parts[:i+1])
    return None

def group_by_article_with_refs(file_path, source_label):
    if not os.path.exists(file_path):
        logger.warning(f"❌ Không tìm thấy file dữ liệu: {file_path}")
        return {}

    logger.info(f"📖 Đang đọc và cấu trúc lại file ({source_label}): {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    grouped_data = {}
    for item in data:
        chi_muc = next((item[k] for k in item if k.strip().lower() == 'chi_muc'), "")
        dieu_key = extract_dieu_key(chi_muc)
        
        if dieu_key:
            if dieu_key not in grouped_data:
                grouped_data[dieu_key] = {"main_lines": [], "ref_texts": set()}
            
            dong_goc = next((str(item[k]).strip() for k in item if k.strip().lower() == 'dong_goc'), "")
            if dong_goc:
                grouped_data[dieu_key]["main_lines"].append(dong_goc)
            
            ds_tham_chieu = next((item[k] for k in item if k.strip().lower() == 'danh_sach_tham_chieu'), [])
            if isinstance(ds_tham_chieu, list):
                for ref in ds_tham_chieu:
                    if isinstance(ref, dict):
                        noi_dung_ref = ref.get("Noi_Dung_Tham_Chieu", "").strip()
                        if noi_dung_ref:
                            grouped_data[dieu_key]["ref_texts"].add(noi_dung_ref)
    
    final_articles = {}
    for key, content in grouped_data.items():
        main_context = "\n".join(content["main_lines"])
        if content["ref_texts"]:
            ref_context = "\n---\n".join(content["ref_texts"])
            full_prompt_context = (
                f"=== NỘI DUNG CHÍNH CỦA ĐIỀU LUẬT ===\n"
                f"{main_context}\n\n"
                f"=== VĂN BẢN THAM CHIẾU LIÊN QUAN ===\n"
                f"{ref_context}"
            )
        else:
            full_prompt_context = f"=== NỘI DUNG CHÍNH CỦA ĐIỀU LUẬT ===\n{main_context}"
            
        final_articles[key] = full_prompt_context
        
    return final_articles

# =====================================================================
# 3. HÀM GENERATE VÀ HẬU XỬ LÝ KIỂM TRA CHẤT LƯỢNG CÂU
# =====================================================================

def execute_single_task(prompt, task_name, tokenizer, model):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # ĐÃ TĂNG MAX_NEW_TOKENS LÊN 2048 ĐỂ TRÁNH BỊ CẮT CỤT CÂU TRẢ LỜI
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=2048, 
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        top_k=20,
        repetition_penalty=1.1
    )
    
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

    try: 
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError: 
        index = 0

    thinking = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

    if not thinking or "<think>" in content:
        full_text = tokenizer.decode(output_ids, skip_special_tokens=True)
        match = re.search(r'<think>(.*?)</think>', full_text, re.DOTALL | re.IGNORECASE)
        if match:
            thinking = match.group(1).strip()
            content = re.sub(r'<think>.*?</think>', '', full_text, flags=re.DOTALL | re.IGNORECASE).strip()

    raw_lines = content.split('\n')
    cleaned_sentences = []
    
    for line in raw_lines:
        line_str = line.strip()
        if not line_str or line_str.startswith("```") or line_str.lower() == "markdown" or line_str.startswith("#"):
            continue
            
        cleaned_line = re.sub(r'^(\[SPLIT\]|[-\*\s\>\|]|\d+\.\s*)+', '', line_str).strip()
        
        # Bộ sửa lỗi thuật ngữ
        if "người dân" in cleaned_line.lower():
            cleaned_line = re.sub(r'người dân', 'người hành nghề', cleaned_line, flags=re.IGNORECASE)
        if "của dân" in cleaned_line.lower():
            cleaned_line = re.sub(r'của dân', 'của cá nhân hành nghề', cleaned_line, flags=re.IGNORECASE)

        if not cleaned_line.endswith("?"):
            continue  

        if len(cleaned_line) > 10:  
            cleaned_sentences.append(cleaned_line)
            
    return thinking, cleaned_sentences

# =====================================================================
# 4. HÀM TỔNG ĐIỀU PHỐI VỚI PROMPT PHÂN TÁCH SIÊU CỨNG CẤU TRÚC
# =====================================================================

def generate_split_scenarios(article_title, full_context, scope_context, source_label, tokenizer, model):
    # Gộp bối cảnh Điều 1 và bối cảnh của Điều luật hiện tại
    combined_context = f"""=== PHẠM VI ĐIỀU CHỈNH CỦA VĂN BẢN (ĐIỀU 1) ===
{scope_context}

=== NỘI DUNG ĐIỀU LUẬT CHÍNH CẦN TẠO CÂU HỎI ({article_title}) ===
{full_context}"""

    prompts = {
        "Pho_Thong": f"""Bạn là một máy sinh dữ liệu pháp lý tự động. Hãy tạo đúng **15 câu hỏi phổ thông** để hỏi về các quy định chung trong tài liệu mục "NỘI DUNG ĐIỀU LUẬT CHÍNH", dựa trên phạm vi của văn bản.
NGHIÊM CẤM: Tuyệt đối KHÔNG được sử dụng từ "người dân", "dân". 
HƯỚNG DẪN XƯNG HÔ: Dùng "người hành nghề", "cá nhân", "tôi", "bác sĩ", "cơ sở y tế".
YÊU CẦU ĐỊNH DẠNG: Xuất ra các câu hỏi, mỗi câu bắt đầu bằng từ khóa [SPLIT]. Không viết lời chào, không giải thích ở cuối.

Dữ liệu:
{combined_context}""",

        "Chi_Tiet": f"""Bạn là một máy sinh dữ liệu pháp lý tự động. Hãy tạo đúng **10 câu hỏi chi tiết** khai thác sâu vào các con số, thời hạn, điều kiện, hoặc các trường hợp ngoại lệ trong tài liệu "NỘI DUNG ĐIỀU LUẬT CHÍNH".
NGHIÊM CẤM: Tuyệt đối KHÔNG được sử dụng từ "người dân", "dân".
YÊU CẦU ĐỊNH DẠNG: Xuất ra các câu hỏi, mỗi câu bắt đầu bằng từ khóa [SPLIT]. Chỉ ghi câu hỏi, không giải thích thêm.

Dữ liệu:
{combined_context}""",

        "Tinh_Huong": f"""Bạn là một máy sinh dữ liệu pháp lý tự động. Hãy xây dựng đúng **10 câu hỏi tình huống thực tế** (có nhân vật, địa điểm, hoàn cảnh) áp dụng quy định trong "NỘI DUNG ĐIỀU LUẬT CHÍNH". Mỗi tình huống phải kết thúc bằng một câu hỏi pháp lý.
NGHIÊM CẤM: Tuyệt đối KHÔNG được sử dụng từ "người dân", "dân".
YÊU CẦU ĐỊNH DẠNG: Xuất ra các câu hỏi, mỗi câu bắt đầu bằng từ khóa [SPLIT]. Tuyệt đối KHÔNG chèn phần giải đáp bên dưới.

Dữ liệu:
{combined_context}""",

        "Binh_Dan": f"""Bạn là một máy sinh dữ liệu pháp lý tự động. Hãy tạo đúng **10 câu hỏi bình dân** mô phỏng tin nhắn chat/hỏi đáp trên mạng xã hội của các nhân viên y tế thắc mắc về tài liệu "NỘI DUNG ĐIỀU LUẬT CHÍNH". 
BẮT BUỘC: Sử dụng từ viết tắt (CCHN, GPHN, BV, BS, SYT, BYT) và văn nói đời thường ("mình", "em", "bác sĩ", "bên em", "quy định chỗ này sao ạ"...).
NGHIÊM CẤM: Tuyệt đối KHÔNG được sử dụng từ "người dân", "dân".
YÊU CẦU ĐỊNH DẠNG: Xuất ra các câu hỏi chat, mỗi câu bắt đầu bằng từ khóa [SPLIT]. Không chèn giải thích hay nhận xét.

Dữ liệu:
{combined_context}""",

        "Chuyen_Sau": f"""Bạn là chuyên gia pháp chế y tế. Hãy tạo đúng **10 câu hỏi chuyên sâu** mang tính chất thanh tra, kiểm tra, hoặc xử lý vi phạm liên quan đến các quy định trong "NỘI DUNG ĐIỀU LUẬT CHÍNH". Câu hỏi dành cho thanh tra sở y tế hoặc luật sư.
NGHIÊM CẤM: Tuyệt đối KHÔNG được sử dụng từ "người dân", "dân".
YÊU CẦU ĐỊNH DẠNG: Xuất ra các câu hỏi, mỗi câu bắt đầu bằng từ khóa [SPLIT]. Không giải thích, không thêm lời dẫn.

Dữ liệu:
{combined_context}"""
    }

    scenarios_thinking = {}
    flat_questions_array = []

    for task_key, task_prompt in prompts.items():
        think, sentences_list = execute_single_task(task_prompt, task_key, tokenizer, model)
        scenarios_thinking[task_key] = think
        
        for sentence in sentences_list:
            flat_questions_array.append({
                "Nguon_Du_Lieu": source_label, 
                "Loai_Cau_Hoi": task_key,
                "Noi_Dung_Cau": sentence
            })

    return scenarios_thinking, flat_questions_array

# =====================================================================
# 5. TIẾN TRÌNH LUỒNG CHẠY CHÍNH (GỘP CHUNG 1 FILE KẾT QUẢ)
# =====================================================================

if __name__ == "__main__":
    model_name = "Qwen/Qwen3-4B-Instruct-2507" 
    logger.info(f"🚀 Khởi chạy và nạp mô hình Local: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype="auto", 
        device_map="auto"
    )

    all_articles_pool = []
    scope_contexts = {} # Biến lưu trữ nội dung Điều 1 của từng file
    
    # --- ĐÃ BỔ SUNG FILE_THONG_TU VÀO CẤU HÌNH ---
    config_files = [
        {"path": FILE_NGHI_DINH, "label": "FILE_NGHI_DINH"},
        {"path": FILE_LUAT, "label": "FILE_LUAT"},
        {"path": FILE_THONG_TU, "label": "FILE_THONG_TU"}
    ]

    # Bước 1: Thu thập dữ liệu và trích xuất Điều 1
    for cfg in config_files:
        articles = group_by_article_with_refs(cfg["path"], cfg["label"])
        
        # Tìm "Điều 1" để làm context phạm vi điều chỉnh
        dieu_1_context = "Không có thông tin Điều 1."
        for title, context in articles.items():
            # Kiểm tra xem chuỗi 'Điều 1' có nằm trong title không (ví dụ: "Chương I-Điều 1")
            if "Điều 1" in title:
                dieu_1_context = context
                logger.info(f"📌 Đã tìm thấy Điều 1 cho {cfg['label']}")
                break
        
        scope_contexts[cfg["label"]] = dieu_1_context
        
        for title, context in articles.items():
            all_articles_pool.append({
                "title": title,
                "context": context,
                "label": cfg["label"]
            })

    total_jobs = len(all_articles_pool)
    logger.info(f"🔎 Tổng cộng phát hiện: {total_jobs} Điều luật cần xử lý trên toàn hệ thống.")

    # Bước 2: Chạy toàn bộ danh sách và gộp chung vào 1 mảng kết quả duy nhất
    output_merged_results = []
    
    for idx, job in enumerate(all_articles_pool):
        title = job["title"]
        full_context = job["context"]
        source_label = job["label"]
        scope_context = scope_contexts[source_label] # Lấy Điều 1 tương ứng với file
        
        logger.info(f" ⏳ [{idx+1}/{total_jobs}] Đang sinh câu hỏi cho {source_label} -> {title}...")
        
        thinking_logs, questions_array = generate_split_scenarios(title, full_context, scope_context, source_label, tokenizer, model)
        
        if questions_array:
            output_merged_results.append({
                "Chi_Muc_Dieu": title,
                "Nguon_Goc_File": source_label,
                "Ngu_Canh_Gop": full_context, # Giữ nguyên ngữ cảnh gốc để theo dõi
                "LLM_Thinking_Scenarios": thinking_logs,
                "Du_Lieu_Sinh_Ra": questions_array 
            })

    # Bước 3: Ghi ra một file JSON gộp duy nhất
    output_final_file = "/workspace/anlk/Luat_Y_Te/data/processed/dataset_phobert_merged_all.json"
    
    # Tạo thư mục chứa file nếu chưa có
    os.makedirs(os.path.dirname(output_final_file), exist_ok=True)
    
    with open(output_final_file, 'w', encoding='utf-8') as f:
        json.dump(output_merged_results, f, ensure_ascii=False, indent=4)
        
    logger.info(f"✨ HOÀN THÀNH TOÀN BỘ TIẾN TRÌNH! File dataset gộp lưu tại: {output_final_file}\n")
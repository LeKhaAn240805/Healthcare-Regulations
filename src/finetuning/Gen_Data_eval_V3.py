import os
SAVE_DIR = "/workspace/anlk/Luat_Y_Te_submit/save"

# =====================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN VÀ MÔI TRƯỜNG CHO HUGGING FACE
# =====================================================================
os.environ["HF_HOME"] = SAVE_DIR
os.environ["HUGGINGFACE_HUB_CACHE"] = f"{SAVE_DIR}/hub"
os.environ["TRANSFORMERS_CACHE"] = f"{SAVE_DIR}/transformers"
os.environ["HF_DATASETS_CACHE"] = f"{SAVE_DIR}/datasets"
os.environ["TORCH_HOME"] = f"{SAVE_DIR}/torch"
os.environ["XDG_CACHE_HOME"] = SAVE_DIR

import pandas as pd
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# =====================================================================
# 2. HÀM TẠO PROMPT YÊU CẦU 1 CÂU HỎI
# =====================================================================
def get_prompts(context):
    return {
        "Pho_Thong": f"""Bạn là một máy sinh dữ liệu pháp lý tự động. Hãy tạo đúng **1 câu hỏi phổ thông** để hỏi về quy định trong tài liệu dưới đây.
NGHIÊM CẤM: Tuyệt đối KHÔNG được sử dụng từ "người dân", "dân". 
HƯỚNG DẪN XƯNG HÔ: Dùng "người hành nghề", "cá nhân", "tôi", "bác sĩ", "cơ sở y tế".
YÊU CẦU ĐỊNH DẠNG: Xuất ra câu hỏi, bắt đầu bằng từ khóa [SPLIT]. Không viết lời chào, không giải thích ở cuối.

Dữ liệu:
{context}""",

        "Chi_Tiet": f"""Bạn là một máy sinh dữ liệu pháp lý tự động. Hãy tạo đúng **1 câu hỏi chi tiết** khai thác sâu vào các con số, thời hạn, điều kiện, hoặc các trường hợp ngoại lệ trong tài liệu dưới đây.
NGHIÊM CẤM: Tuyệt đối KHÔNG được sử dụng từ "người dân", "dân".
YÊU CẦU ĐỊNH DẠNG: Xuất ra câu hỏi, bắt đầu bằng từ khóa [SPLIT]. Chỉ ghi câu hỏi, không giải thích thêm.

Dữ liệu:
{context}""",

        "Tinh_Huong": f"""Bạn là một máy sinh dữ liệu pháp lý tự động. Hãy xây dựng đúng **1 câu hỏi tình huống thực tế** (có nhân vật, địa điểm, hoàn cảnh) áp dụng quy định trong tài liệu dưới đây. Tình huống phải kết thúc bằng một câu hỏi pháp lý.
NGHIÊM CẤM: Tuyệt đối KHÔNG được sử dụng từ "người dân", "dân".
YÊU CẦU ĐỊNH DẠNG: Xuất ra câu hỏi, bắt đầu bằng từ khóa [SPLIT]. Tuyệt đối KHÔNG chèn phần giải đáp bên dưới.

Dữ liệu:
{context}""",

        "Binh_Dan": f"""Bạn là một máy sinh dữ liệu pháp lý tự động. Hãy tạo đúng **1 câu hỏi bình dân** mô phỏng tin nhắn chat/hỏi đáp trên mạng xã hội của nhân viên y tế thắc mắc về tài liệu dưới đây. 
BẮT BUỘC: Sử dụng từ viết tắt (CCHN, GPHN, BV, BS, SYT, BYT) và văn nói đời thường ("mình", "em", "bác sĩ", "bên em", "quy định chỗ này sao ạ"...).
NGHIÊM CẤM: Tuyệt đối KHÔNG được sử dụng từ "người dân", "dân".
YÊU CẦU ĐỊNH DẠNG: Xuất ra câu hỏi chat, bắt đầu bằng từ khóa [SPLIT]. Không chèn giải thích hay nhận xét.

Dữ liệu:
{context}""",

        "Chuyen_Sau": f"""Bạn là chuyên gia pháp chế y tế. Hãy tạo đúng **1 câu hỏi chuyên sâu** mang tính chất thanh tra, kiểm tra, hoặc xử lý vi phạm liên quan đến các quy định trong tài liệu dưới đây. Câu hỏi dành cho thanh tra sở y tế hoặc luật sư.
NGHIÊM CẤM: Tuyệt đối KHÔNG được sử dụng từ "người dân", "dân".
YÊU CẦU ĐỊNH DẠNG: Xuất ra câu hỏi, bắt đầu bằng từ khóa [SPLIT]. Không giải thích, không thêm lời dẫn.

Dữ liệu:
{context}"""
    }

# =====================================================================
# 3. HÀM GỌI MÔ HÌNH VÀ XỬ LÝ HẬU KỲ
# =====================================================================
def generate_question_local(prompt, tokenizer, model):
    messages = [{"role": "user", "content": prompt}]
    
    # Bật enable_thinking=True nếu mô hình hỗ trợ (ví dụ Qwen-Instruct)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # Đặt max_new_tokens=512 vì ta chỉ cần sinh 1 câu hỏi, không cần sinh quá dài
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512, 
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )
    
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 
    content = tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")

    # Xóa thẻ <think>...</think> nếu có
    if "<think>" in content or "</think>" in content:
        content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL | re.IGNORECASE).strip()

    # Xử lý làm sạch chuỗi: lấy dòng có chứa câu hỏi, xóa chữ [SPLIT]
    raw_lines = content.split('\n')
    for line in raw_lines:
        line_str = line.strip()
        if not line_str or line_str.startswith("```"):
            continue
            
        cleaned_line = re.sub(r'^(\[SPLIT\]|[-\*\s\>\|]|\d+\.\s*)+', '', line_str).strip()
        
        # Bộ sửa lỗi thuật ngữ
        if "người dân" in cleaned_line.lower():
            cleaned_line = re.sub(r'người dân', 'người hành nghề', cleaned_line, flags=re.IGNORECASE)
        if "của dân" in cleaned_line.lower():
            cleaned_line = re.sub(r'của dân', 'của cá nhân hành nghề', cleaned_line, flags=re.IGNORECASE)

        if cleaned_line.endswith("?") and len(cleaned_line) > 10:
            return cleaned_line # Trả về ngay câu hỏi hợp lệ đầu tiên tìm thấy
            
    # Fallback nếu không tìm thấy dấu chấm hỏi
    return re.sub(r'^(\[SPLIT\]|[-\*\s\>\|]|\d+\.\s*)+', '', content).strip()

# =====================================================================
# 4. LUỒNG CHẠY CHÍNH (READ CSV -> GEN -> SAVE CSV)
# =====================================================================
if __name__ == "__main__":
    # 4.1 Khởi tạo mô hình (Thay tên model đúng với phiên bản bạn đang có)
    model_name = "Qwen/Qwen3-4B-Instruct-2507" 
    print(f"🚀 Đang nạp mô hình {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype="auto", 
        device_map="auto"
    )
    
    # 4.2 Đọc dữ liệu
    file_input = "/workspace/anlk/Luat_Y_Te_submit/data/Grouth_Trouth_V3.csv"
    file_output = "/workspace/anlk/Luat_Y_Te_submit/data/Grouth_Trouth_V3_Gen.csv"
    
    print(f"📖 Đang đọc file gốc: {file_input}")
    df_goc = pd.read_csv(file_input)
    du_lieu_moi = []

    # 4.3 Vòng lặp sinh dữ liệu
    for index, row in df_goc.iterrows():
        print(f"⏳ Đang xử lý dòng {index + 1}/{len(df_goc)}...")
        
        context = f"Luật liên quan: {row['luật liên quan']}\nNội dung: {row['Câu trả lời']}"
        prompts = get_prompts(context)
        
        for loai, p_template in prompts.items():
            try:
                cau_hoi_moi = generate_question_local(p_template, tokenizer, model)
                du_lieu_moi.append({
                    "STT": f"{row['STT']}_{loai}",
                    "Câu hỏi": cau_hoi_moi,
                    "luật liên quan": row['luật liên quan'],
                    "Câu trả lời": row['Câu trả lời'], 
                    "nguồn": row['nguồn']
                })
            except Exception as e:
                print(f"❌ Lỗi ở dòng {index}, loại {loai}: {e}")

    # 4.4 Lưu ra file CSV
    os.makedirs(os.path.dirname(file_output), exist_ok=True)
    df_moi = pd.DataFrame(du_lieu_moi)
    df_moi.to_csv(file_output, index=False, encoding="utf-8-sig")
    print(f"✨ Đã tạo xong file mới tại: {file_output}")
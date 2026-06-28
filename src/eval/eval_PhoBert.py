import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, accuracy_score

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# ==========================================
csv_path = "/workspace/anlk/Luat_Y_Te_submit/data/Grouth_Trouth_V3_Gen.csv"
model_path = "/workspace/anlk/Luat_Y_Te_submit/save/finetuning_PhoBert_base_V2/final_model"
output_csv = "/workspace/anlk/Luat_Y_Te_submit/src/eval/Evaluation_Results_V3.csv"
error_csv = "/workspace/anlk/Luat_Y_Te_submit/src/eval/Error_Analysis_V3.csv"

# ==========================================
# 2. ĐỌC VÀ XỬ LÝ DỮ LIỆU TỪ CSV
# ==========================================
print(f"Đang đọc dữ liệu từ {csv_path}...")
try:
    df = pd.read_csv(csv_path)
except Exception as e:
    print(f"Lỗi khi đọc file CSV: {e}")
    exit()

def get_true_label(luat_lien_quan):
    if pd.isna(luat_lien_quan):
        return 0  
    
    text = str(luat_lien_quan).lower()
    
    if "thông tư" in text or "tt-byt" in text or "tt- byt" in text or "/tt" in text:
        return 2
    elif "nghị định" in text or "nđ-cp" in text:
        return 1
    else:
        return 0

df['true_label'] = df['luật liên quan'].apply(get_true_label)
print(f"Đã tạo nhãn thành công cho {len(df)} câu hỏi.")

print("\n--- Phân bổ dữ liệu theo nhãn Ground Truth ---")
print(df['true_label'].value_counts())
print("-" * 50)

# ==========================================
# 3. TẢI MÔ HÌNH VÀ TOKENIZER
# ==========================================
print("Đang tải mô hình PhoBERT (3 nhãn)...")
try:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
except Exception as e:
    print(f"Lỗi khi tải mô hình: Không tìm thấy model tại {model_path}. Vui lòng kiểm tra lại.")
    exit()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# ==========================================
# 4. TIẾN HÀNH DỰ ĐOÁN (INFERENCE)
# ==========================================
print("Bắt đầu dự đoán trên tập dữ liệu...")
predictions = []

for index, row in df.iterrows():
    question = str(row['Câu hỏi'])
    
    inputs = tokenizer(question, return_tensors="pt", truncation=True, max_length=256, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
    prediction_id = torch.argmax(probabilities, dim=-1).item()
    predictions.append(prediction_id)

df['predicted_label'] = predictions

# ==========================================
# 5. ĐÁNH GIÁ VÀ IN BÁO CÁO (EVALUATION)
# ==========================================
print("\n" + "="*50)
print("BÁO CÁO KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH PHOBERT (3 NHÃN)")
print("="*50)

target_names = ['FILE_LUAT (0)', 'FILE_NGHI_DINH (1)', 'FILE_THONG_TU (2)']

acc = accuracy_score(df['true_label'], df['predicted_label'])
print(f"Độ chính xác tổng thể (Accuracy): {acc * 100:.2f}%\n")

report = classification_report(df['true_label'], df['predicted_label'], target_names=target_names)
print(report)

# Lưu toàn bộ kết quả
df.to_csv(output_csv, index=False, encoding='utf-8-sig')
print(f"✅ Đã lưu TOÀN BỘ kết quả dự đoán vào file: {output_csv}")

# ==========================================
# 6. LỌC VÀ LƯU RIÊNG CÁC CÂU ĐOÁN SAI (BỎ CỘT CÂU TRẢ LỜI)
# ==========================================
label_dict = {0: "LUẬT", 1: "NGHỊ ĐỊNH", 2: "THÔNG TƯ"}

# Lọc các row có nhãn dự đoán khác nhãn thực tế
df_errors = df[df['true_label'] != df['predicted_label']].copy()

# Thêm cột diễn giải bằng chữ
df_errors['True_Label_Name'] = df_errors['true_label'].map(label_dict)
df_errors['Predicted_Label_Name'] = df_errors['predicted_label'].map(label_dict)

# CHỈ CHỌN CÁC CỘT CẦN THIẾT ĐỂ PHÂN TÍCH
cols_to_keep = ['Câu hỏi', 'True_Label_Name', 'Predicted_Label_Name', 'luật liên quan']
# Lọc qua existing_cols để tránh lỗi nếu tên cột trong file CSV gốc của bạn khác đi một chút
existing_cols = [c for c in cols_to_keep if c in df_errors.columns]

# Tạo dataframe mới gọn gàng hơn
df_errors_clean = df_errors[existing_cols]

# Lưu ra file CSV riêng
df_errors_clean.to_csv(error_csv, index=False, encoding='utf-8-sig')
print(f"❌ Đã trích xuất {len(df_errors_clean)} câu ĐOÁN SAI (đã ẩn nội dung trả lời cho gọn) và lưu vào file: {error_csv}")
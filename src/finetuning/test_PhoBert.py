import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN MÔ HÌNH VÀ NHÃN KHỚP VỚI KHI TRAIN
# ==========================================
# CẬP NHẬT: Đảm bảo thư mục này chứa mô hình đã được train với 3 class (Luật, Nghị định, Thông tư)
model_path = "/workspace/anlk/Luat_Y_Te/save/finetuning/final_model"

# CẬP NHẬT: Thêm label thứ 3 vào dictionary
id2label = {
    0: "FILE_LUAT (Luật)", 
    1: "FILE_NGHI_DINH (Nghị định)",
    2: "FILE_THONG_TU (Thông tư)"
}

print("Đang tải mô hình và tokenizer từ ổ đĩa...")
try:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    print("Tải mô hình thành công!\n")
except Exception as e:
    print(f"Lỗi: Không tìm thấy mô hình tại '{model_path}'. Hãy chắc chắn bạn đã chạy xong file train với 3 nhãn.")
    exit()

# Đưa mô hình vào GPU nếu có, nếu không thì dùng CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval() # Chuyển mô hình sang chế độ đánh giá (Inference mode)

# ==========================================
# 2. DANH SÁCH CÁC CÂU BẠN MUỐN CHẠY THỬ NGHIỆM
# ==========================================
test_sentences = [
    "Quy trình đánh giá việc đáp ứng Thực hành tốt thử kỹ thuật mới, phương pháp mới hoặc thử thiết bị y tế trên lâm sàng được thực hiện như thế nào?", # Kỳ vọng: Luật
  
]

# ==========================================
# 3. TIẾN HÀNH DỰ ĐOÁN
# ==========================================
print("--- KẾT QUẢ PHÂN LOẠI THỬ NGHIỆM ---")

for i, sentence in enumerate(test_sentences, 1):
    # 1. Tokenize câu văn đầu vào
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=256, padding=True)
    
    # Đẩy dữ liệu đầu vào lên cùng thiết bị với mô hình (GPU/CPU)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # 2. Chạy qua mô hình để lấy logits mà không tính toán gradient
    with torch.no_grad():
        outputs = model(**inputs)
    
    # 3. Tính xác suất (Softmax) từ đầu ra logits
    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
    
    # Lấy vị trí nhãn có xác suất cao nhất
    prediction_id = torch.argmax(probabilities, dim=-1).item()
    confidence = probabilities[0][prediction_id].item()
    
    # 4. In kết quả ra màn hình
    predicted_label = id2label.get(prediction_id, "Không xác định")
    print(f"Câu {i}: '{sentence}'")
    print(f"  👉 Dự đoán: {predicted_label} (Độ tự tin: {confidence * 100:.2f}%)")
    print("-" * 50)
import os
import json
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer
)
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt # THÊM VÀO: Thư viện để vẽ biểu đồ

# ==========================================
# 0. CẤU HÌNH ĐƯỜNG DẪN LƯU TRỮ
# ==========================================
SAVE_DIR = "/workspace/anlk/Luat_Y_Te/save/finetuning_PhoBert_base"
CHECKPOINT_DIR = os.path.join(SAVE_DIR, "checkpoints")
LOG_DIR = os.path.join(SAVE_DIR, "logs")
FINAL_MODEL_DIR = os.path.join(SAVE_DIR, "final_model")

# Tạo các thư mục nếu chưa tồn tại
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(FINAL_MODEL_DIR, exist_ok=True)

# ==========================================
# 1. ĐỌC VÀ TIỀN XỬ LÝ DỮ LIỆU
# ==========================================
file_path = '/workspace/anlk/Luat_Y_Te/data/processed/dataset_phobert_merged_all.json'

print("--- BẮT ĐẦU ĐỌC FILE JSON ---")
with open(file_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"Tổng số block dữ liệu lớn (mục lục điều) đọc được: {len(data)}")

texts = []
labels = []
label_map = {"FILE_LUAT": 0, "FILE_NGHI_DINH": 1, "FILE_THONG_TU": 2}

# Lặp qua dữ liệu để trích xuất Noi_Dung_Cau và Nguon_Du_Lieu
total_raw_questions = 0
for item in data:
    du_lieu_sinh_ra = item.get('Du_Lieu_Sinh_Ra', [])
    total_raw_questions += len(du_lieu_sinh_ra)
    for question in du_lieu_sinh_ra:
        noi_dung = question.get('Noi_Dung_Cau', '').strip()
        nguon = question.get('Nguon_Du_Lieu', '').strip()
        
        if noi_dung and nguon in label_map:
            texts.append(noi_dung)
            labels.append(label_map[nguon])

print(f"Tổng số câu hỏi thô tìm thấy trong cấu trúc JSON: {total_raw_questions}")
print(f"Số câu hỏi hợp lệ đưa vào huấn luyện (đúng nhãn Luật/Nghị định/Thông tư): {len(texts)}")

# Chuyển đổi thành Hugging Face Dataset
df = pd.DataFrame({'text': texts, 'label': labels})
hf_dataset = Dataset.from_pandas(df)

# Chia tập dữ liệu: 80% Train, 20% Test (Validation)
hf_dataset = hf_dataset.train_test_split(test_size=0.2, seed=42)

print(f"-> Số lượng mẫu dùng để TRAIN: {len(hf_dataset['train'])} câu")
print(f"-> Số lượng mẫu dùng để VALIDATION: {len(hf_dataset['test'])} câu")
print("------------------------------------------\n")

# ==========================================
# 2. KHỞI TẠO TOKENIZER & CHUẨN BỊ DỮ LIỆU ĐẦU VÀO
# ==========================================
model_ckpt = "vinai/phobert-base-v2"
tokenizer = AutoTokenizer.from_pretrained(model_ckpt)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=256)

print("Đang tiến hành Tokenize dữ liệu văn bản...")
tokenized_datasets = hf_dataset.map(tokenize_function, batched=True)

# ==========================================
# 3. KHỞI TẠO MÔ HÌNH PHO-BERT
# ==========================================
model = AutoModelForSequenceClassification.from_pretrained(model_ckpt, num_labels=3)

# ==========================================
# 4. THIẾT LẬP CÁC HÀM ĐÁNH GIÁ VÀ HUẤN LUYỆN
# ==========================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    acc = accuracy_score(labels, predictions)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

logging_steps = 50 

training_args = TrainingArguments(
    output_dir=CHECKPOINT_DIR,            
    eval_strategy="epoch",                
    save_strategy="epoch",                      
    learning_rate=2e-5,                         
    per_device_train_batch_size=16,             
    per_device_eval_batch_size=16,              
    num_train_epochs=3,                         
    weight_decay=0.01,                          
    load_best_model_at_end=True,                
    metric_for_best_model="f1",
    logging_steps=logging_steps,          
    logging_dir=LOG_DIR                   
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)

# ==========================================
# 5. BẮT ĐẦU FINE-TUNING VÀ LƯU MÔ HÌNH
# ==========================================
print("\n--- BẮT ĐẦU QUÁ TRÌNH HUẤN LUYỆN REALTIME ---")
trainer.train()

# Lưu lại model và tokenizer sau khi huấn luyện xong
trainer.save_model(FINAL_MODEL_DIR)       
tokenizer.save_pretrained(FINAL_MODEL_DIR) 

print(f"\n✨ Hoàn thành! Model đã được lưu tại thư mục: {FINAL_MODEL_DIR}")

# ==========================================
# 6. VẼ VÀ LƯU BIỂU ĐỒ LOSS
# ==========================================
print("\n--- ĐANG VẼ BIỂU ĐỒ LOSS ---")
# Lấy lịch sử log từ trainer
log_history = trainer.state.log_history

train_steps = []
train_loss = []
eval_steps = []
eval_loss = []

# Trích xuất dữ liệu loss
for entry in log_history:
    if 'loss' in entry:
        train_steps.append(entry['step'])
        train_loss.append(entry['loss'])
    elif 'eval_loss' in entry:
        eval_steps.append(entry['step'])
        eval_loss.append(entry['eval_loss'])

# Vẽ biểu đồ
plt.figure(figsize=(10, 6))
plt.plot(train_steps, train_loss, label='Training Loss', color='blue', linewidth=2)

# Nếu có eval_loss (thường được log theo epoch) thì vẽ lên cùng biểu đồ
if eval_loss:
    plt.plot(eval_steps, eval_loss, label='Validation Loss', color='red', marker='o', linewidth=2)

plt.title('Training and Validation Loss Over Steps', fontsize=14)
plt.xlabel('Training Steps', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)

# Lưu biểu đồ vào thư mục
plot_path = os.path.join(SAVE_DIR, "loss_curve.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"📉 Đã lưu biểu đồ Loss tại: {plot_path}")

# (Tùy chọn) Hiển thị biểu đồ nếu chạy trên notebook/môi trường có hỗ trợ GUI
# plt.show()
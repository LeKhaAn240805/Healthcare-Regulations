import os
import re
import json
import gc
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datasets import Dataset

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer
)

# =========================================================
# 0. CONFIG
# =========================================================

# Folder chứa toàn bộ văn bản
VAN_BAN_Y_TE_DIR = "/workspace/anlk/Luat_Y_Te/data_yte_suckhoe"

# Dataset classification
CLASSIFY_JSON_PATH = (
    "/workspace/anlk/Luat_Y_Te/data/processed/"
    "dataset_phobert_merged_all.json"
)

# Save folder
SAVE_DIR = (
    "/workspace/anlk/Luat_Y_Te/save/"
    "Pretrain_finetuning_PhoBert_base_V3"
)

INTERMEDIATE_MODEL_DIR = os.path.join(
    SAVE_DIR,
    "pretrained_context_model"
)

FINAL_MODEL_DIR = os.path.join(
    SAVE_DIR,
    "final_classification_model"
)

os.makedirs(INTERMEDIATE_MODEL_DIR, exist_ok=True)
os.makedirs(FINAL_MODEL_DIR, exist_ok=True)

MODEL_BASE = "vinai/phobert-base-v2"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\n🚀 Device: {DEVICE}")

# =========================================================
# 1. PREPROCESS FUNCTION
# =========================================================

def clean_and_chunk_legal_text(file_path):

    # =====================================================
    # READ FILE
    # =====================================================

    try:

        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

    except UnicodeDecodeError:

        try:

            with open(file_path, "r", encoding="latin-1") as f:
                text = f.read()

            print(f"⚠️ Latin-1 fallback: {file_path}")

        except Exception as e:

            print(f"❌ Cannot read file: {file_path}")
            print(e)

            return []

    except Exception as e:

        print(f"❌ Error opening file: {file_path}")
        print(e)

        return []

    # =====================================================
    # EMPTY FILE
    # =====================================================

    if len(text.strip()) == 0:

        print(f"⚠️ Empty file: {file_path}")

        return []

    # =====================================================
    # FIND CONTENT START
    # =====================================================

    start_patterns = [

        # Điều 1
        r'(?i)điều\s+1\b',

        # Chương I
        r'(?i)chương\s+i\b',

        # Phần thứ nhất
        r'(?i)phần\s+thứ\s+nhất',

        # Mục I
        r'(?m)^\s*I\.\s',

        # 1.
        r'(?m)^\s*1\.\s',

        # QUYẾT NGHỊ
        r'(?i)quyết\s+nghị\s*:',

        # BÁO CÁO
        r'(?i)báo\s+cáo'
    ]

    start_index = None

    matched_pattern = None

    for pattern in start_patterns:

        match = re.search(pattern, text)

        if match:

            start_index = match.start()

            matched_pattern = pattern

            break

    # =====================================================
    # NOT FOUND
    # =====================================================

    if start_index is None:

        print(f"\n⚠️ NO START SECTION: {file_path}")

        preview = text[:1000]

        preview = preview.replace("\n", " ")

        print(f"🔍 Preview: {preview}")

        return []

    print(
        f"✅ Match [{matched_pattern}] "
        f"| {os.path.basename(file_path)}"
    )

    # =====================================================
    # CUT CONTENT
    # =====================================================

    text = text[start_index:]

    # =====================================================
    # REMOVE NƠI NHẬN
    # =====================================================

    text = re.split(
        r'(?i)nơi\s+nhận\s*:',
        text
    )[0]

    # =====================================================
    # SPLIT LINES
    # =====================================================

    lines = [
        line.strip()
        for line in text.split("\n")
        if line.strip()
    ]

    if len(lines) == 0:

        print(f"⚠️ No lines after preprocess: {file_path}")

        return []

    # =====================================================
    # NOISE
    # =====================================================

    noise_keywords = [

        "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM",

        "Độc lập - Tự do - Hạnh phúc",

        "---------------",

        "_______________",

        "-------",

        "CHÍNH PHỦ",

        "BỘ Y TẾ"
    ]

    processed_chunks = []

    current_chunk = []

    # =====================================================
    # CREATE CHUNKS
    # =====================================================

    for line in lines:

        # Skip noise
        if any(
            noise in line
            for noise in noise_keywords
        ):
            continue

        # Skip too short
        if len(line.strip()) < 3:
            continue

        # Remove page numbers
        if re.fullmatch(r'\d+', line.strip()):
            continue

        current_chunk.append(line)

        # Chunk conditions
        if (

            len(current_chunk) >= 4

            or line.endswith(".")

            or line.endswith(";")

            or line.endswith(":")

        ):

            chunk_text = " ".join(current_chunk)

            chunk_text = re.sub(
                r'\s+',
                ' ',
                chunk_text
            ).strip()

            # Remove extra spaces
            chunk_text = re.sub(
                r'\.{2,}',
                '.',
                chunk_text
            )

            if len(chunk_text) > 30:

                processed_chunks.append(
                    chunk_text
                )

            current_chunk = []

    # =====================================================
    # REMAINING
    # =====================================================

    if current_chunk:

        chunk_text = " ".join(current_chunk)

        chunk_text = re.sub(
            r'\s+',
            ' ',
            chunk_text
        ).strip()

        if len(chunk_text) > 30:

            processed_chunks.append(
                chunk_text
            )

    # =====================================================
    # DEBUG EMPTY CHUNK
    # =====================================================

    if len(processed_chunks) == 0:

        print(f"\n⚠️ NO CHUNKS CREATED: {file_path}")

        preview = text[:1000]

        preview = preview.replace("\n", " ")

        print(f"🔍 Preview: {preview}")

    return processed_chunks


# =========================================================
# 2. MLM PRETRAINING
# =========================================================

print("\n" + "=" * 70)
print("🚀 STAGE 1: MLM PRETRAINING")
print("=" * 70)

raw_texts = []

total_txt_files = 0

valid_files = 0

# =========================================================
# RECURSIVE SCAN
# =========================================================

for root, dirs, files in os.walk(VAN_BAN_Y_TE_DIR):

    for filename in files:

        if filename.lower().endswith(".txt"):

            total_txt_files += 1

            file_path = os.path.join(
                root,
                filename
            )

            try:

                chunks = clean_and_chunk_legal_text(
                    file_path
                )

                if len(chunks) > 0:

                    raw_texts.extend(chunks)

                    valid_files += 1

                print(
                    f"📄 {filename} "
                    f"| chunks = {len(chunks)}"
                )

            except Exception as e:

                print(
                    f"❌ Error file: {file_path}"
                )

                print(e)

# =========================================================
# SUMMARY
# =========================================================

print("\n" + "=" * 70)

print(f"📄 Total txt files: {total_txt_files}")

print(f"✅ Valid files: {valid_files}")

print(f"🧠 Total chunks: {len(raw_texts)}")

print("=" * 70)

if len(raw_texts) == 0:

    raise ValueError(
        "❌ No pretraining data!"
    )

# =========================================================
# DATASET MLM
# =========================================================

mlm_dataset = Dataset.from_dict({

    "text": raw_texts
})

mlm_dataset = mlm_dataset.train_test_split(

    test_size=0.1,

    seed=42
)

# =========================================================
# TOKENIZER
# =========================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_BASE
)

# =========================================================
# TOKENIZE MLM
# =========================================================

def tokenize_mlm(examples):

    return tokenizer(

        examples["text"],

        padding="max_length",

        truncation=True,

        max_length=256
    )

print("\n🔄 Tokenizing MLM dataset...")

tokenized_mlm_dataset = mlm_dataset.map(

    tokenize_mlm,

    batched=True,

    remove_columns=["text"]
)

# =========================================================
# MLM MODEL
# =========================================================

mlm_model = AutoModelForMaskedLM.from_pretrained(
    MODEL_BASE
)

# =========================================================
# MLM COLLATOR
# =========================================================

data_collator = DataCollatorForLanguageModeling(

    tokenizer=tokenizer,

    mlm=True,

    mlm_probability=0.15
)

# =========================================================
# MLM ARGS
# =========================================================

mlm_args = TrainingArguments(

    output_dir=os.path.join(
        INTERMEDIATE_MODEL_DIR,
        "checkpoints"
    ),

    eval_strategy="epoch",

    save_strategy="epoch",

    learning_rate=2e-5,

    per_device_train_batch_size=8,

    per_device_eval_batch_size=8,

    num_train_epochs=3,

    weight_decay=0.01,

    logging_steps=50,

    save_total_limit=1,

    report_to="none",

    fp16=torch.cuda.is_available()
)

# =========================================================
# MLM TRAINER
# =========================================================

mlm_trainer = Trainer(

    model=mlm_model,

    args=mlm_args,

    train_dataset=tokenized_mlm_dataset["train"],

    eval_dataset=tokenized_mlm_dataset["test"],

    data_collator=data_collator
)

# =========================================================
# TRAIN MLM
# =========================================================

print("\n🚀 Starting MLM pretraining...")

mlm_trainer.train()

# =========================================================
# SAVE MLM
# =========================================================

mlm_trainer.save_model(
    INTERMEDIATE_MODEL_DIR
)

tokenizer.save_pretrained(
    INTERMEDIATE_MODEL_DIR
)

print("\n✨ MLM model saved!")

# =========================================================
# CLEAR MEMORY
# =========================================================

del mlm_model
del mlm_trainer

gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()

# =========================================================
# 3. CLASSIFICATION FINETUNING
# =========================================================

print("\n" + "=" * 70)
print("🎯 STAGE 2: CLASSIFICATION FINETUNING")
print("=" * 70)

# =========================================================
# LOAD JSON
# =========================================================

with open(
    CLASSIFY_JSON_PATH,
    "r",
    encoding="utf-8"
) as f:

    json_data = json.load(f)

texts = []

labels = []

label_map = {

    "FILE_LUAT": 0,

    "FILE_NGHI_DINH": 1,

    "FILE_THONG_TU": 2
}

# =========================================================
# READ DATA
# =========================================================

for item in json_data:

    for question in item.get(
        "Du_Lieu_Sinh_Ra",
        []
    ):

        noi_dung = question.get(
            "Noi_Dung_Cau",
            ""
        ).strip()

        nguon = question.get(
            "Nguon_Du_Lieu",
            ""
        ).strip()

        if (
            noi_dung
            and nguon in label_map
        ):

            texts.append(noi_dung)

            labels.append(
                label_map[nguon]
            )

print(
    f"\n📚 Classification samples: {len(texts)}"
)

# =========================================================
# DATASET
# =========================================================

df = pd.DataFrame({

    "text": texts,

    "label": labels
})

clf_dataset = Dataset.from_pandas(df)

clf_dataset = clf_dataset.train_test_split(

    test_size=0.2,

    seed=42
)

# =========================================================
# TOKENIZER
# =========================================================

clf_tokenizer = AutoTokenizer.from_pretrained(
    INTERMEDIATE_MODEL_DIR
)

# =========================================================
# TOKENIZE CLASSIFICATION
# =========================================================

def tokenize_clf(examples):

    return clf_tokenizer(

        examples["text"],

        padding="max_length",

        truncation=True,

        max_length=256
    )

print("\n🔄 Tokenizing classification dataset...")

tokenized_clf_dataset = clf_dataset.map(

    tokenize_clf,

    batched=True
)

# =========================================================
# MODEL
# =========================================================

clf_model = AutoModelForSequenceClassification.from_pretrained(

    INTERMEDIATE_MODEL_DIR,

    num_labels=3,

    ignore_mismatched_sizes=True
)

# =========================================================
# METRICS
# =========================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(
        logits,
        axis=-1
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(

            labels,

            predictions,

            average="weighted"
        )
    )

    acc = accuracy_score(
        labels,
        predictions
    )

    return {

        "accuracy": acc,

        "f1": f1,

        "precision": precision,

        "recall": recall
    }

# =========================================================
# TRAINING ARGS
# =========================================================

clf_args = TrainingArguments(

    output_dir=os.path.join(
        FINAL_MODEL_DIR,
        "checkpoints"
    ),

    eval_strategy="epoch",

    save_strategy="epoch",

    learning_rate=2e-5,

    per_device_train_batch_size=8,

    per_device_eval_batch_size=8,

    num_train_epochs=3,

    weight_decay=0.01,

    load_best_model_at_end=True,

    metric_for_best_model="f1",

    logging_steps=50,

    save_total_limit=1,

    report_to="none",

    fp16=torch.cuda.is_available()
)

# =========================================================
# TRAINER
# =========================================================

clf_trainer = Trainer(

    model=clf_model,

    args=clf_args,

    train_dataset=tokenized_clf_dataset["train"],

    eval_dataset=tokenized_clf_dataset["test"],

    processing_class=clf_tokenizer,

    compute_metrics=compute_metrics
)

# =========================================================
# TRAIN
# =========================================================

print("\n🚀 Starting classification finetuning...")

clf_trainer.train()

# =========================================================
# SAVE MODEL
# =========================================================

clf_trainer.save_model(
    FINAL_MODEL_DIR
)

clf_tokenizer.save_pretrained(
    FINAL_MODEL_DIR
)

print("\n✨ Training completed!")

print(
    f"\n📁 Final model:\n{FINAL_MODEL_DIR}"
)

# =========================================================
# LOSS CURVE
# =========================================================

print("\n📉 Plotting loss curve...")

log_history = clf_trainer.state.log_history

train_steps = []

train_loss = []

eval_steps = []

eval_loss = []

for entry in log_history:

    if "loss" in entry:

        train_steps.append(
            entry["step"]
        )

        train_loss.append(
            entry["loss"]
        )

    elif "eval_loss" in entry:

        eval_steps.append(
            entry["step"]
        )

        eval_loss.append(
            entry["eval_loss"]
        )

# =========================================================
# PLOT
# =========================================================

plt.figure(figsize=(10, 6))

plt.plot(

    train_steps,

    train_loss,

    label="Training Loss",

    linewidth=2
)

if len(eval_loss) > 0:

    plt.plot(

        eval_steps,

        eval_loss,

        label="Validation Loss",

        marker="o",

        linewidth=2
    )

plt.title(
    "Classification Training & Validation Loss"
)

plt.xlabel("Steps")

plt.ylabel("Loss")

plt.legend()

plt.grid(
    True,
    linestyle="--",
    alpha=0.7
)

plot_path = os.path.join(
    SAVE_DIR,
    "classification_loss_curve.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

print(
    f"\n📉 Loss curve saved:\n{plot_path}"
)

import os
import json
import re
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    set_seed
)

# =========================================================
# 0. CONFIG
# =========================================================

SEED = 42
set_seed(SEED)

MODEL_NAME = "vinai/phobert-base-v2"

DATA_PATH = "/workspace/anlk/Luat_Y_Te_submit/data/processed/dataset_phobert_merged_all.json"

SAVE_DIR = "/workspace/anlk/Luat_Y_Te_submit/save/phobert_legal_base_v2"

CHECKPOINT_DIR = os.path.join(SAVE_DIR, "checkpoints")
LOG_DIR = os.path.join(SAVE_DIR, "logs")
FINAL_MODEL_DIR = os.path.join(SAVE_DIR, "final_model")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(FINAL_MODEL_DIR, exist_ok=True)

# =========================================================
# 1. LOAD DATA
# =========================================================

print("\n========== LOAD DATA ==========\n")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

texts = []
labels = []

label_map = {
    "FILE_LUAT": 0,
    "FILE_NGHI_DINH": 1,
    "FILE_THONG_TU": 2
}

# =========================================================
# 2. TEXT CLEANING
# =========================================================

def clean_text(text):

    text = text.lower()

    text = re.sub(r"\s+", " ", text)

    return text.strip()

total_questions = 0

for item in data:

    generated_data = item.get("Du_Lieu_Sinh_Ra", [])

    total_questions += len(generated_data)

    for q in generated_data:

        text = q.get("Noi_Dung_Cau", "").strip()

        label_name = q.get("Nguon_Du_Lieu", "").strip()

        if text and label_name in label_map:

            text = clean_text(text)

            texts.append(text)

            labels.append(label_map[label_name])

print(f"Total raw questions: {total_questions}")
print(f"Valid samples: {len(texts)}")

# =========================================================
# 3. DATAFRAME
# =========================================================

df = pd.DataFrame({
    "text": texts,
    "label": labels
})

print("\n========== LABEL DISTRIBUTION ==========\n")
print(df["label"].value_counts())

# =========================================================
# 4. STRATIFIED SPLIT
# =========================================================

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label"],
    random_state=SEED
)

print("\n========== DATA SPLIT ==========\n")

print(f"Train size: {len(train_df)}")
print(f"Validation size: {len(val_df)}")

# =========================================================
# 5. CONVERT TO HF DATASET
# =========================================================

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

# =========================================================
# 6. TOKENIZER
# =========================================================

print("\n========== TOKENIZING ==========\n")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

MAX_LENGTH = 192

def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH
    )

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

val_dataset = val_dataset.map(
    tokenize_function,
    batched=True
)

# =========================================================
# 7. DYNAMIC PADDING
# =========================================================

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

# =========================================================
# 8. MODEL
# =========================================================

print("\n========== LOAD MODEL ==========\n")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3
)

# =========================================================
# 9. METRICS
# =========================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro"
    )

    acc = accuracy_score(labels, predictions)

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }

# =========================================================
# 10. TRAINING ARGUMENTS
# =========================================================

training_args = TrainingArguments(

    # output
    output_dir=CHECKPOINT_DIR,

    # evaluation
    eval_strategy="epoch",
    save_strategy="epoch",

    # learning
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_steps=200,

    # batch size
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,

    # gradient accumulation
    gradient_accumulation_steps=2,

    # epochs
    num_train_epochs=5,

    # regularization
    weight_decay=0.01,

    # mixed precision
    fp16=True,

    # logging
    logging_steps=50,

    # best model
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,

    # save
    save_total_limit=2,

    # disable wandb
    report_to="none",

    # seed
    seed=SEED
)

# =========================================================
# 11. TRAINER
# =========================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    processing_class=tokenizer,

    data_collator=data_collator,

    compute_metrics=compute_metrics,

    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=2
        )
    ]
)

# =========================================================
# 12. TRAIN
# =========================================================

print("\n========== START TRAINING ==========\n")

trainer.train()

# =========================================================
# 13. SAVE MODEL
# =========================================================

print("\n========== SAVE MODEL ==========\n")

trainer.save_model(FINAL_MODEL_DIR)

tokenizer.save_pretrained(FINAL_MODEL_DIR)

print(f"Model saved at: {FINAL_MODEL_DIR}")

# =========================================================
# 14. EVALUATION
# =========================================================

print("\n========== EVALUATION ==========\n")

predictions = trainer.predict(val_dataset)

pred_labels = np.argmax(
    predictions.predictions,
    axis=-1
)

true_labels = predictions.label_ids

# =========================================================
# CLASSIFICATION REPORT
# =========================================================

print("\n========== CLASSIFICATION REPORT ==========\n")

report = classification_report(
    true_labels,
    pred_labels,
    target_names=[
        "LUAT",
        "NGHI_DINH",
        "THONG_TU"
    ]
)

print(report)

# =========================================================
# CONFUSION MATRIX
# =========================================================

print("\n========== CONFUSION MATRIX ==========\n")

cm = confusion_matrix(
    true_labels,
    pred_labels
)

print(cm)

# =========================================================
# 15. SAVE METRICS
# =========================================================

metrics_path = os.path.join(
    SAVE_DIR,
    "classification_report.txt"
)

with open(metrics_path, "w", encoding="utf-8") as f:

    f.write(report)

    f.write("\n\nConfusion Matrix:\n")

    f.write(str(cm))

print(f"\nMetrics saved at: {metrics_path}")

# =========================================================
# 16. PLOT LOSS CURVE
# =========================================================

print("\n========== PLOT LOSS ==========\n")

log_history = trainer.state.log_history

train_steps = []
train_losses = []

eval_steps = []
eval_losses = []

for log in log_history:

    if "loss" in log:

        train_steps.append(log["step"])
        train_losses.append(log["loss"])

    if "eval_loss" in log:

        eval_steps.append(log["step"])
        eval_losses.append(log["eval_loss"])

plt.figure(figsize=(10, 6))

plt.plot(
    train_steps,
    train_losses,
    label="Training Loss",
    linewidth=2
)

plt.plot(
    eval_steps,
    eval_losses,
    label="Validation Loss",
    marker="o",
    linewidth=2
)

plt.title("Training vs Validation Loss")

plt.xlabel("Training Steps")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plot_path = os.path.join(
    SAVE_DIR,
    "loss_curve.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"Loss curve saved at: {plot_path}")

# =========================================================
# 17. FINAL RESULTS
# =========================================================

final_metrics = trainer.evaluate()

from visualization import generate_all_figures

generate_all_figures(
    trainer=trainer,
    train_dataset=train_dataset,
    val_dataset=val_dataset,
    tokenizer=tokenizer,
    true_labels=true_labels,
    pred_labels=pred_labels,
    save_dir=SAVE_DIR,
    train_df=train_df,
    val_df=val_df
)

print("\n========== FINAL METRICS ==========\n")

for key, value in final_metrics.items():

    print(f"{key}: {value:.4f}")

print("\n========== DONE ==========\n")
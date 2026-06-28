import csv
import json
import time
import re
from pathlib import Path
from loguru import logger
import argparse

import sys
import os

# Thêm path gốc vào sys.path để import được src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline.rag_pipeline import RAGPipeline

def clean_text(text):
    if not text:
        return ""
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()

def calculate_word_overlap(text1, text2):
    set1 = set(clean_text(text1).split())
    set2 = set(clean_text(text2).split())
    if not set1 or not set2:
        return 0.0
    intersection = set1.intersection(set2)
    return len(intersection) / len(set1.union(set2))

def evaluate(ground_truth_path: str, output_path: str, top_k: int = 5):
    logger.info(f"Đọc dữ liệu Ground Truth từ: {ground_truth_path}")
    
    # Khởi tạo Pipeline
    pipeline = RAGPipeline.from_config(top_k=top_k)
    
    results = []
    
    retrieval_hit_count = 0
    total_valid_questions = 0
    total_duration_ms = 0
    
    try:
        with open(ground_truth_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                stt = row.get('stt', '')
                question = row.get('Câu hỏi', '').strip()
                gt_ref = row.get('luật liên quan', '').strip()
                gt_answer = row.get('Câu trả lời', '').strip()
                source_link = row.get('nguồn', '').strip()
                
                # Bỏ qua các câu hỏi rỗng hoặc không có ý nghĩa
                if not question or len(question) < 5:
                    logger.warning(f"Bỏ qua dòng {stt} vì câu hỏi rỗng hoặc không hợp lệ")
                    continue
                
                total_valid_questions += 1
                logger.info(f"Đang xử lý câu {stt}: {question}")
                
                # Gọi RAG pipeline
                pred = pipeline.query(question=question)
                
                # Parsing kết quả
                pred_answer = pred.get("answer", "")
                pred_sources = pred.get("sources", [])
                duration_ms = pred.get("duration_ms", 0)
                
                total_duration_ms += duration_ms
                
                # Đánh giá Retrieval: Precision & Recall
                relevant_retrieved = 0
                for s in pred_sources:
                    loc = f"Điều {s.get('article', '')} {s.get('document_id', '')}".lower()
                    
                    if gt_ref and clean_text(gt_ref) != "":
                        ref_clean = clean_text(gt_ref)
                        if ref_clean in clean_text(s.get('content', '')) or ref_clean in clean_text(loc):
                            relevant_retrieved += 1
                
                hit = (relevant_retrieved > 0)
                if hit:
                    retrieval_hit_count += 1
                
                precision = relevant_retrieved / top_k if top_k > 0 else 0
                recall = 1.0 if hit else 0.0  # Giả sử mỗi câu hỏi có 1 văn bản đích chính
                
                # Đánh giá Answer Generation bằng Prompt LLM
                prompt = f"""Bạn là chuyên gia đánh giá hệ thống hỏi đáp luật y tế.

Nhiệm vụ:
- So sánh câu trả lời của hệ thống với ground truth.
- Chấm điểm trên thang điểm 10.
- Chỉ đánh giá dựa trên độ đúng pháp lý, độ đầy đủ và tính chính xác của nội dung.
- Không quá quan trọng khác biệt văn phong.

Tiêu chí chấm điểm:
- 9-10:
  Nội dung đúng hoàn toàn, đầy đủ điều luật/chế tài/yêu cầu pháp lý quan trọng.

- 7-8:
  Đúng phần lớn nội dung nhưng thiếu một vài chi tiết nhỏ.

- 5-6:
  Đúng một phần nhưng còn thiếu ý quan trọng hoặc diễn đạt chưa chính xác.

- 3-4:
  Có liên quan nhưng sai hoặc thiếu nhiều thông tin pháp lý quan trọng.

- 0-2:
  Sai nghiêm trọng hoặc không liên quan.

Ground Truth:
{gt_answer}

Predicted Answer:
{pred_answer}

[Yêu Cầu Tuyệt Đối]: Bạn KHÔNG ĐƯỢC dùng thẻ <think>, KHÔNG ĐƯỢC suy luận dài dòng. 
Hãy trả ra NGAY LẬP TỨC đúng một chuỗi JSON hợp lệ theo định dạng sau:
{{
  "score": <điểm từ 0-10>,
  "reason": "<giải thích ngắn>"
}}"""
                try:
                    messages = [{"role": "user", "content": prompt}]
                    llm_eval_out = pipeline.generator._call_qwen(messages).strip()
                    
                    # Trích xuất Json bằng regex thay vì cắt chuỗi thủ công
                    import re
                    json_match = re.search(r"\{.*?\}", llm_eval_out, flags=re.DOTALL)
                    
                    if json_match:
                        llm_eval_out = json_match.group(0)
                    else:
                        # Fallback nếu không có dấu ngoặc nhọn
                        llm_eval_out = llm_eval_out
                        
                    llm_eval_res = json.loads(llm_eval_out)
                    
                    llm_eval_score = float(llm_eval_res.get("score", 0))
                    llm_eval_reason = str(llm_eval_res.get("reason", ""))
                except Exception as e:
                    logger.error(f"[Xong câu {stt}] Lỗi parse kết quả LLM eval: {e} - LLM out: {locals().get('llm_eval_out', '')}")
                    llm_eval_score = 0.0
                    llm_eval_reason = f"Lỗi Parser LLM JSON: {e}"
                
                # Baseline Overlap cũ
                word_overlap_score = calculate_word_overlap(gt_answer, pred_answer)
                
                result_row = {
                    "stt": stt,
                    "question": question,
                    "gt_ref": gt_ref,
                    "gt_answer": gt_answer,
                    "gt_source_link": source_link,
                    "pred_answer": pred_answer,
                    "pred_sources": [s.get("metadata", {}) for s in pred_sources], # Lưu gọn metadata
                    "duration_ms": duration_ms,
                    "retrieval_hit": hit,
                    "precision": precision,
                    "recall": recall,
                    "answer_word_overlap": word_overlap_score,
                    "llm_eval_score": llm_eval_score,
                    "llm_eval_reason": llm_eval_reason
                }
                
                results.append(result_row)
                
                logger.info(f"[Xong câu {stt}] - LLM Score: {llm_eval_score}/10 | Reason: {llm_eval_reason}")

    except Exception as e:
        logger.error(f"Lỗi khi xử lý file: {str(e)}")
    
    # Tính toán tổng quan phần đánh giá
    if total_valid_questions > 0:
        retrieval_accuracy = (retrieval_hit_count / total_valid_questions) * 100
        avg_duration = total_duration_ms / total_valid_questions
        avg_overlap = sum(r["answer_word_overlap"] for r in results) / total_valid_questions
        avg_precision = sum(r["precision"] for r in results) / total_valid_questions
        avg_recall = sum(r["recall"] for r in results) / total_valid_questions
        avg_llm_score = sum(r["llm_eval_score"] for r in results) / total_valid_questions
    else:
        retrieval_accuracy = 0
        avg_duration = 0
        avg_overlap = 0
        avg_precision = 0
        avg_recall = 0
        avg_llm_score = 0
        
    summary = {
        "metrics": {
            "total_questions_evaluated": total_valid_questions,
            "retrieval_accuracy_percent": round(retrieval_accuracy, 2),
            "average_precision": round(avg_precision, 4),
            "average_recall": round(avg_recall, 4),
            "average_response_time_ms": round(avg_duration, 2),
            "average_answer_word_overlap": round(avg_overlap, 4),
            "average_llm_score_out_of_10": round(avg_llm_score, 2)
        },
        "details": results
    }
    
    # Ghi file JSON
    with open(output_path, 'w', encoding='utf-8') as out_f:
        json.dump(summary, out_f, ensure_ascii=False, indent=4)
        
    logger.success(f"Hoàn thành đánh giá! Đã lưu kết quả tại: {output_path}")
    logger.success(f"Tổng câu hỏi: {total_valid_questions}")
    logger.success(f"Độ chính xác truy xuất (Retrieval Accuracy): {retrieval_accuracy:.2f}%")
    logger.success(f"Độ phụ thuộc từ vựng (Avg Overlap): {avg_overlap:.4f}")
    logger.success(f"Điểm LLM trung bình: {avg_llm_score:.2f}/10")
    logger.success(f"Thời gian trung bình: {avg_duration:.2f} ms")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Đánh giá RAG pipeline dựa trên tập Ground Truth")
    parser.add_argument('--input', type=str, default='GrouthTrouth1.csv', help='Đường dẫn file CSV Ground Truth')
    parser.add_argument('--output', type=str, default='data/processed/evaluation_results.json', help='Đường dẫn xuất kết quả (JSON)')
    parser.add_argument('--top_k', type=int, default=5, help='Số lượng văn bản truy xuất (Top K)')
    
    args = parser.parse_args()
    
    input_file = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), args.input)
    output_file = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), args.output)
    
    # Tạo thư mục chứa output nếu chưa có
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    evaluate(input_file, output_file, top_k=args.top_k)

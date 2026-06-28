# LuatY-te AI — Giao diện Hỏi đáp Pháp luật Y tế

## Tài liệu này

Giao diện web cho hệ thống RAG truy vấn 3 văn bản pháp luật y tế:
- **Luật 15/2023/QH15** — Luật Khám bệnh, chữa bệnh
- **Nghị định 96/2023/NĐ-CP** — Hướng dẫn chi tiết Luật
- **Thông tư 32/2023/TT-BYT** — Quy định chi tiết cụ thể

## Cách chạy

### 1. Kích hoạt môi trường

```bash
conda activate luatyte
# hoặc
source activate luatyte
```

### 2. Chạy server API

```bash
cd /workspace/anlk/Luat_Y_Te
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 9088 --reload
```

Server chạy tại: **http://localhost:9088**

### 3. Mở giao diện

Mở trình duyệt truy cập: **http://localhost:9088**

---

## Các tab trong giao diện

### 💬 Hỏi đáp
- Nhập câu hỏi pháp lý về Luật, Nghị định hoặc Thông tư
- Chọn **phạm vi lọc**: Tất cả / Chỉ Luật / Chỉ Nghị định / Chỉ Thông tư
- Dưới mỗi câu trả lời hiển thị **nguồn tham chiếu** chính xác từ retriever:
  - 📜 Luật 15/2023 (Điều + Chương)
  - 📘 Nghị định 96/2023 (Điều + Chương)
  - 📗 Thông tư 32/2023 (Mục + Chi mục)
  - Điểm relevance (%)
  - Link nguồn gốc từ thuvienphapluat.vn
- Click vào nguồn để mở modal xem chi tiết điều luật
- Nút **"Hỏi về điều này"** trong modal để chuyển sang tab Hỏi đáp

### 📜 Tra cứu Điều luật
- Tìm kiếm theo từ khóa
- Lọc theo văn bản: Luật / Nghị định / Thông tư
- Lọc theo Chương
- Click card để mở modal chi tiết

### ❓ FAQ thường gặp
- 20 câu hỏi pháp lý phổ biến
- Tìm kiếm theo từ khóa
- Click để xem câu trả lời mở rộng

### 📊 Thống kê
- Số lượng điều luật từng văn bản
- Phân bố theo Chương
- Nguồn dữ liệu gốc

---

## Cấu trúc nguồn tham chiếu (Sources)

Nguồn hiển thị đúng như `retriever.search()` trả về:

| Văn bản | Type | Label | Icon |
|---------|------|-------|------|
| Luật 15/2023 | `law_article` | `Điều N. Tiêu đề (Chương X)` | 📜 |
| Nghị định 96 | `decree_article` | `Điều N. Tiêu đề (Chương X)` | 📘 |
| Thông tư 32 | `thongtu_article` | `Chi_Muc (Mục/Điều)` | 📗 |
| FAQ | `faq` | Câu hỏi (tối đa 80 ký tự) | ❓ |

---

## Yêu cầu hệ thống

- Python 3.10+
- PyTorch (CUDA nếu có GPU)
- FastAPI + Uvicorn
- Node.js không cần thiết (pure HTML/CSS/JS)

## Xử lý lỗi thường gặp

**Lỗi: "Index chưa được tạo"**
```bash
python scripts/build_index.py
```

**Server không khởi động được**
```bash
# Kiểm tra port đang bị chiếm
lsof -i :9088
# Hoặc dùng port khác
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 9000
```

**Không hiển thị FAQ**
- Đảm bảo file `data/processed/faq_chunks.json` tồn tại
- Nếu chưa có: tạo file `CacCauHoiThuongGap.txt` trong thư mục gốc rồi chạy lại `build_index.py`

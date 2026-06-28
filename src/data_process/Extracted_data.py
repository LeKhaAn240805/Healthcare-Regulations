import re
import json
import os

# Đường dẫn file
input_file = '/workspace/anlk/Luat_Y_Te/data/LuatKhamBenhChuaBenh2023.txt'
output_file = '/workspace/anlk/Luat_Y_Te/data/processed/LuatKhamBenhChuaBenh2023_extracted.json'

pattern_inline = re.compile(
    r'(?:quy định tại\s+|\(\s*|và\s+|,\s*|\btại\s+)?'
    r'('
        r'(?:các\s+)?(?:điều|khoản|điểm|chương|mục|phụ lục|mẫu)\s+'
        r'(?:số\s+)?'
        r'(?:'
            r'\d+'
            r'|[a-zđ](?=[\s,\)\.]|$)'
            r'|[IVXLCDM]+(?=[\s,\)\.]|$)'
        r')'
        r'[^.]*?' 
    r')'
    r'\s+'
    r'(của Luật Khám bệnh, chữa bệnh|Nghị định này|Điều này|Khoản này|Điểm này|Luật này|Thông tư này|Nghị định số 96/2023/NĐ-CP|Nghị định 96/2023/NĐ-CP)(?:\)?)', 
    re.IGNORECASE
)

# Các pattern Regex cho từng cấp bậc văn bản
re_chuong = re.compile(r'^(Chương\s+[IVXLCDM]+)', re.IGNORECASE)
re_muc = re.compile(r'^(Mục\s+\d+)', re.IGNORECASE)
re_tieu_muc = re.compile(r'^(Tiểu mục\s+\d+)', re.IGNORECASE)
re_dieu = re.compile(r'^(Điều\s+\d+)', re.IGNORECASE)
re_khoan = re.compile(r'^(\d+)\.')
re_diem = re.compile(r'^([a-zđ])\)', re.IGNORECASE)
re_gach_dau_dong = re.compile(r'^[-+]\s+') 

extracted_data = []

# =========================================================================
# HÀM XỬ LÝ NÂNG CẤP: TÁCH THAM CHIẾU & THỪA HƯỞNG NGỮ CẢNH NGƯỢC (BACKWARD INHERITANCE)
# =========================================================================
def process_references(matches):
    refs = []
    split_pattern = re.compile(
        r'\s+và\s+(?=(?:điều|khoản|điểm|chương|mục|phụ lục|mẫu)\b)'
        r'|\s+hoặc\s+(?=(?:điều|khoản|điểm|chương|mục|phụ lục|mẫu)\b)'
        r'|,\s*(?=(?:điều|khoản|điểm|chương|mục|phụ lục|mẫu)\b)', 
        re.IGNORECASE
    )
    
    # Định nghĩa trọng số cấp bậc (Càng lớn cấp càng cao)
    ranks = {'điểm': 1, 'khoản': 2, 'điều': 3, 'mục': 4, 'chương': 5, 'phụ lục': 6, 'mẫu': 7}
    
    for match in matches:
        raw_noi_dung = match[0].strip()
        van_ban = match[1].strip()
        
        # Tách nhỏ nội dung ban đầu
        sub_parts = split_pattern.split(raw_noi_dung)
        
        # Bước 1: Làm sạch sơ bộ râu ria của từng phần sau khi bẻ tách
        cleaned_sub_parts = []
        for part in sub_parts:
            part = part.strip()
            if not part: continue
            
            part = re.sub(r'\s+ban hành kèm theo.*$', '', part, flags=re.IGNORECASE)
            part = re.sub(r'\s+của$', '', part, flags=re.IGNORECASE)
            if "quy định tại" in part.lower():
                part = re.split(r'quy định tại\s+', part, flags=re.IGNORECASE)[-1]
            
            part = part.strip()
            if part:
                cleaned_sub_parts.append(part)
        
        # Bước 2: Thuật toán duyệt ngược từ Phải qua Trái để truyền ngữ cảnh lên các cụm thiếu
        context_by_rank = {i: "" for i in range(1, 8)}
        final_parts = []
        
        for part in reversed(cleaned_sub_parts):
            # Tìm cấp bậc lớn nhất đang có trong sub-part này
            max_rank = 0
            for kw, rank in ranks.items():
                if re.search(r'\b' + kw + r'\b', part, re.IGNORECASE):
                    if rank > max_rank:
                        max_rank = rank
            
            # Lưu lại cấu trúc ngữ cảnh mà part này sở hữu vào kho lưu trữ tạm thời
            for kw, rank in ranks.items():
                m = re.search(r'\b(' + kw + r'\b.*)$', part, re.IGNORECASE)
                if m:
                    context_by_rank[rank] = m.group(1).strip()
            
            # Nếu part hiện tại có cấp bậc thấp, tìm kiếm ngữ cảnh cấp cao hơn từ các phần đã duyệt bên phải
            inherited_context = ""
            for r in range(max_rank + 1, 8):
                if context_by_rank[r]:
                    inherited_context = context_by_rank[r]
                    break  # Lấy ngữ cảnh cấp cao gần nhất bao bọc nó
            
            # Tiến hành "vá" ngữ cảnh vào đuôi nếu tìm thấy
            if inherited_context:
                part = f"{part} {inherited_context}"
            
            final_parts.append(part)
            
        # Đảo ngược mảng lại về đúng thứ tự đọc ban đầu câu
        final_parts.reverse()
        
        # Đóng gói dữ liệu cấu trúc trả về
        for part in final_parts:
            refs.append({
                "Noi_Dung_Trich_Xuat": part, 
                "Van_Ban_Tham_Chieu": van_ban
            })
            
    return refs

if not os.path.exists(input_file):
    print(f"Lỗi: Không tìm thấy file tại {input_file}")
else:
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

        current_id = 1
        current_chuong = current_muc = current_tieu_muc = None
        current_dieu = current_khoan = current_diem = None
        current_parent_point = None

        for line in lines:
            original_line = line.strip()
            if not original_line: continue

            m_chuong = re_chuong.match(original_line)
            m_muc = re_muc.match(original_line)
            m_tieu_muc = re_tieu_muc.match(original_line)
            m_dieu = re_dieu.match(original_line)
            m_khoan = re_khoan.match(original_line)
            m_diem = re_diem.match(original_line)
            m_gach = re_gach_dau_dong.match(original_line)

            is_new_level = any([m_chuong, m_muc, m_tieu_muc, m_dieu, m_khoan, m_diem, m_gach])

            if is_new_level:
                if m_chuong:
                    current_chuong = m_chuong.group(1); current_muc = current_tieu_muc = current_dieu = current_khoan = current_diem = None
                if m_muc:
                    current_muc = m_muc.group(1); current_tieu_muc = current_dieu = current_khoan = current_diem = None
                if m_tieu_muc:
                    current_tieu_muc = m_tieu_muc.group(1); current_dieu = current_khoan = current_diem = None
                if m_dieu:
                    current_dieu = m_dieu.group(1); current_khoan = current_diem = None
                if m_khoan:
                    current_khoan = f"khoản {m_khoan.group(1)}"; current_diem = None
                if m_diem:
                    current_diem = f"điểm {m_diem.group(1)}"
                    current_parent_point = original_line

                temp_cap_bac = "0"
                if m_gach: temp_cap_bac = "7"  
                elif m_diem: temp_cap_bac = "6"
                elif m_khoan: temp_cap_bac = "5"
                elif m_dieu: temp_cap_bac = "4"
                elif m_tieu_muc: temp_cap_bac = "3"
                elif m_muc: temp_cap_bac = "2"
                elif m_chuong: temp_cap_bac = "1"

                parts = []
                if current_chuong: parts.append(current_chuong)
                if current_muc: parts.append(current_muc)
                if current_tieu_muc: parts.append(current_tieu_muc)
                if current_dieu: parts.append(current_dieu)
                if current_khoan: parts.append(current_khoan)
                if current_diem: parts.append(current_diem)
                chi_muc_str = "-".join(parts) if parts else None

                row_data = {
                    "ID": current_id,
                    "Dong_Goc": original_line,
                    "Chi_Muc": chi_muc_str,
                    "Cap_Bac": temp_cap_bac,  
                    "Diem_Cha": None,
                    "Danh_Sach_Tham_Chieu": []
                }

                if temp_cap_bac == "7":
                    row_data["Diem_Cha"] = current_parent_point

                matches_inline = pattern_inline.findall(original_line)
                row_data["Danh_Sach_Tham_Chieu"] = process_references(matches_inline)

                extracted_data.append(row_data)
                current_id += 1 

            else:
                if len(extracted_data) > 0:
                    extracted_data[-1]["Dong_Goc"] += f"\n{original_line}"
                    matches_inline_continuation = pattern_inline.findall(original_line)
                    extracted_data[-1]["Danh_Sach_Tham_Chieu"].extend(process_references(matches_inline_continuation))
                else:
                    row_data = {
                        "ID": current_id,
                        "Dong_Goc": original_line,
                        "Chi_Muc": "Phần mở đầu",
                        "Cap_Bac": "0",  
                        "Diem_Cha": None,
                        "Danh_Sach_Tham_Chieu": []
                    }
                    matches_inline_intro = pattern_inline.findall(original_line)
                    row_data["Danh_Sach_Tham_Chieu"] = process_references(matches_inline_intro)

                    extracted_data.append(row_data)
                    current_id += 1

    # Lưu file kết quả
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as jsonfile:
        json.dump(extracted_data, jsonfile, ensure_ascii=False, indent=4)

    print(f"Đã xử lý xong toàn diện! Hệ thống đã tự động vá thành công ngữ cảnh cho các trường hợp đồng tham chiếu.")
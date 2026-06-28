import json
import re
import unicodedata
import os

def normalize_text(text):
    if not text: return ""
    return unicodedata.normalize('NFC', str(text)).strip()

def parse_chi_muc(chi_muc_str):
    if not chi_muc_str: return {}
    chi_muc_str = normalize_text(chi_muc_str)
    parts = chi_muc_str.split('-')
    res = {}
    for p in parts:
        p = p.strip()
        if p.startswith('Phần '): res['Phần'] = p.replace('Phần ', '').strip()
        elif p.startswith('Chương '): res['Chương'] = p.replace('Chương ', '').strip()
        elif p.startswith('Mục '): res['Mục'] = p.replace('Mục ', '').strip()
        elif p.startswith('Tiểu mục '): res['Tiểu mục'] = p.replace('Tiểu mục ', '').strip()
        elif p.startswith('Điều '): res['Điều'] = p.replace('Điều ', '').strip()
        elif p.startswith('khoản '): res['khoản'] = p.replace('khoản ', '').strip()
        elif p.startswith('điểm '): res['điểm'] = p.replace('điểm ', '').strip()
    return res

def make_tuple_key(d):
    return (d.get('Phần'), d.get('Chương'), d.get('Mục'), 
            d.get('Tiểu mục'), d.get('Điều'), d.get('khoản'), d.get('điểm'))

def format_context_to_str(d):
    parts = []
    if d.get('Phần'): parts.append(f"Phần {d['Phần']}")
    if d.get('Chương'): parts.append(f"Chương {d['Chương']}")
    if d.get('Mục'): parts.append(f"Mục {d['Mục']}")
    if d.get('Tiểu mục'): parts.append(f"Tiểu mục {d['Tiểu mục']}")
    if d.get('Điều'): parts.append(f"Điều {d['Điều']}")
    if d.get('khoản'): parts.append(f"khoản {d['khoản']}")
    if d.get('điểm'): parts.append(f"điểm {d['điểm']}")
    return "-".join(parts)

def extract_elements(text):
    text = normalize_text(text)
    khoan = re.search(r'khoản\s+(\d+)', text, re.IGNORECASE)
    dieu = re.search(r'Điều\s+(\d+)', text, re.IGNORECASE)
    chuong = re.search(r'Chương\s+([IVXLCDM]+)', text, re.IGNORECASE)
    
    diems = []
    diem_start_match = re.search(r'\b(?:các\s+)?điểm\s+', text, re.IGNORECASE)
    if diem_start_match:
        start_idx = diem_start_match.end()
        remaining_text = text[start_idx:]
        stop_match = re.search(r'\b(khoản|Điều|Chương|quy\s+định|về|của|tại|luật|nghị\s+định|[-;.,\n])', remaining_text, re.IGNORECASE)
        sub_text = remaining_text[:stop_match.start()] if stop_match else remaining_text
        found = re.findall(r'\b([a-zđ])\b', sub_text, re.IGNORECASE)
        if found: diems = [d.lower() for d in found]
            
    return {
        'Chương': chuong.group(1) if chuong else None, 
        'Điều': dieu.group(1) if dieu else None, 
        'khoản': khoan.group(1) if khoan else None, 
        'diems': diems
    }

def get_content_with_children(target_ctx, map_components):
    target_tuple = make_tuple_key(target_ctx)
    results = {}
    for key, val in map_components.items():
        is_match = True
        for i in range(7):
            if target_tuple[i] is not None and key[i] != target_tuple[i]:
                is_match = False
                break
        if is_match: results[key] = val
    return results

# --- HÀM MỚI: XÂY DỰNG KHO DỮ LIỆU ---
def build_corpus_index(filepath):
    """Đọc file JSON và tạo bộ từ điển tra cứu nhanh cho từng văn bản"""
    if not os.path.exists(filepath):
        print(f"Cảnh báo: Không tìm thấy {filepath}")
        return None, None, []
        
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    map_components = {}
    map_parents = {}
    
    for item in data:
        chi_muc = normalize_text(item.get('Chi_Muc', ''))
        dong_goc = item.get('Dong_Goc', '')
        if chi_muc:
            parsed = parse_chi_muc(chi_muc)
            tuple_key = make_tuple_key(parsed)
            map_components[tuple_key] = dong_goc
            if 'Điều' in parsed:
                map_parents[parsed['Điều']] = {
                    'Phần': parsed.get('Phần'), 'Chương': parsed.get('Chương'),
                    'Mục': parsed.get('Mục'), 'Tiểu mục': parsed.get('Tiểu mục')
                }
    return map_components, map_parents, data

def main():
    # 1. KHAI BÁO ĐƯỜNG DẪN CÁC FILE (Thay đổi đường dẫn Nghị định cho đúng thực tế)
    paths = {
        "luat": '/workspace/anlk/Luat_Y_Te/data/processed/LuatKhamBenhChuaBenh2023_Bo_sung_Tham_Chieu.json',
        "nghi_dinh": '/workspace/anlk/Luat_Y_Te/data/processed/NghiDinh96_Bo_sung_Tham_Chieu.json', 
        "thong_tu": '/workspace/anlk/Luat_Y_Te/data/processed/ThongTu32_extracted.json'
    }
    output_path = '/workspace/anlk/Luat_Y_Te/data/processed/ThongTu32_Bo_sung_Tham_Chieu.json'

    # 2. TẢI VÀ LẬP CHỈ MỤC TẤT CẢ VĂN BẢN VÀO BỘ NHỚ
    print("Đang nạp kho dữ liệu đa văn bản (Corpus)...")
    corpuses = {}
    for doc_type, path in paths.items():
        m_comp, m_par, raw_data = build_corpus_index(path)
        corpuses[doc_type] = {
            "map_components": m_comp,
            "map_parents": m_par,
            "data": raw_data
        }

    thong_tu_data = corpuses["thong_tu"]["data"]
    if not thong_tu_data: return

    print("Đang phân tích tham chiếu chéo...")
    for item in thong_tu_data:
        current_chi_muc = normalize_text(item.get('Chi_Muc', ''))
        if not current_chi_muc: continue
        curr_parsed = parse_chi_muc(current_chi_muc)
        danh_sach_tc = item.get('Danh_Sach_Tham_Chieu', [])
        
        for ref in danh_sach_tc:
            van_ban_tc = normalize_text(ref.get('Van_Ban_Tham_Chieu', ''))
            noi_dung_tx = normalize_text(ref.get('Noi_Dung_Trich_Xuat', ''))
            
            # --- ĐỊNH TUYẾN KHO DỮ LIỆU (ROUTER) ---
            target_corpus = corpuses["thong_tu"] # Mặc định là tra trong chính Thông tư
            van_ban_tc_lower = van_ban_tc.lower()
            
            if "luật" in van_ban_tc_lower:
                target_corpus = corpuses["luat"]
            elif "nghị định" in van_ban_tc_lower:
                target_corpus = corpuses["nghi_dinh"]
                
            map_comp = target_corpus["map_components"]
            map_par = target_corpus["map_parents"]
            
            if not map_comp:
                ref['Noi_Dung_Tham_Chieu'] = "Lỗi: Không tìm thấy kho dữ liệu của văn bản đích."
                continue
            
            # --- ÁP DỤNG THUẬT TOÁN BÓC TÁCH ---
            contexts_to_check = []
            absolute_dieus = re.findall(r'Điều\s+(\d+)', noi_dung_tx, re.IGNORECASE)
            
            if absolute_dieus:
                for d_num in absolute_dieus:
                    ctx_abs = {k: None for k in ['Phần', 'Chương', 'Mục', 'Tiểu mục', 'Điều', 'khoản', 'điểm']}
                    ctx_abs['Điều'] = d_num
                    if d_num in map_par:
                        for k, v in map_par[d_num].items(): ctx_abs[k] = v
                            
                    khoan_truoc = re.search(r'khoản\s+(\d+)\s+(?:của\s+)?Điều\s+' + d_num, noi_dung_tx, re.IGNORECASE)
                    khoan_sau = re.search(r'Điều\s+' + d_num + r'\s+khoản\s+(\d+)', noi_dung_tx, re.IGNORECASE)
                    if khoan_truoc: ctx_abs['khoản'] = khoan_truoc.group(1)
                    elif khoan_sau: ctx_abs['khoản'] = khoan_sau.group(1)
                    
                    ctx_abs['tag_type'] = 'absolute'
                    contexts_to_check.append(ctx_abs)
            
            is_local = any(kw in van_ban_tc_lower for kw in ["này", "thông tư này"])
            # Nếu đang trỏ sang văn bản khác, ngữ cảnh local (của TT32) là vô nghĩa, bắt buộc dùng absolute.
            if (is_local or not absolute_dieus) and target_corpus == corpuses["thong_tu"]:
                ctx_local = {
                    'Phần': curr_parsed.get('Phần'), 'Chương': curr_parsed.get('Chương'),
                    'Mục': curr_parsed.get('Mục'), 'Tiểu mục': curr_parsed.get('Tiểu mục'),
                    'Điều': curr_parsed.get('Điều'), 'khoản': curr_parsed.get('khoản'),
                    'điểm': curr_parsed.get('điểm')
                }
                
                if "điều này" in van_ban_tc_lower:
                    ctx_local['khoản'] = ctx_local['điểm'] = None
                elif "chương này" in van_ban_tc_lower:
                    ctx_local['Mục'] = ctx_local['Tiểu mục'] = ctx_local['Điều'] = ctx_local['khoản'] = ctx_local['điểm'] = None
                
                nd_elements = extract_elements(noi_dung_tx)
                if nd_elements['khoản'] and not absolute_dieus: ctx_local['khoản'] = nd_elements['khoản']
                
                target_diems = nd_elements['diems'] if nd_elements['diems'] else [None]
                for d in target_diems:
                    ctx_final_local = ctx_local.copy()
                    if d: ctx_final_local['điểm'] = d
                    ctx_final_local['tag_type'] = 'local'
                    contexts_to_check.append(ctx_final_local)
            
            # --- TRUY XUẤT NỘI DUNG ---
            results_abs = []
            results_local = []
            seen_keys = set()
            
            for ctx in contexts_to_check:
                tag_type = ctx.pop('tag_type', None) 
                matched_items = get_content_with_children(ctx, map_comp)
                
                for match_key, content in matched_items.items():
                    if match_key in seen_keys: continue
                    seen_keys.add(match_key)
                    
                    match_ctx = {'Phần': match_key[0], 'Chương': match_key[1], 'Mục': match_key[2], 'Tiểu mục': match_key[3], 'Điều': match_key[4], 'khoản': match_key[5], 'điểm': match_key[6]}
                    formatted_str = f"[{format_context_to_str(match_ctx)}]: {content}"
                    
                    if tag_type == 'absolute': results_abs.append(formatted_str)
                    else: results_local.append(formatted_str)
            
            if results_abs and results_local:
                tx_lower = noi_dung_tx.lower()
                connector = "\n"
                if "trừ" in tx_lower: connector = ". Trừ các trường hợp quy định tại \n"
                elif "đồng thời" in tx_lower: connector = "\nĐồng thời:\n"
                elif "và" in tx_lower: connector = "\nVà:\n"
                ref['Noi_Dung_Tham_Chieu'] = "\n".join(results_abs) + connector + "\n".join(results_local)
            elif results_abs: ref['Noi_Dung_Tham_Chieu'] = "\n".join(results_abs)
            elif results_local: ref['Noi_Dung_Tham_Chieu'] = "\n".join(results_local)
            else:
                doc_name = "Luật" if "luật" in van_ban_tc_lower else ("Nghị định" if "nghị định" in van_ban_tc_lower else "Thông tư")
                ref['Noi_Dung_Tham_Chieu'] = f"Không tìm thấy nội dung tham chiếu trong kho dữ liệu của {doc_name}."

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(thong_tu_data, f, ensure_ascii=False, indent=4)
        
    print(f"Thành công! File Thông tư 32 cập nhật tham chiếu chéo đã lưu tại: {output_path}")

if __name__ == '__main__':
    main()
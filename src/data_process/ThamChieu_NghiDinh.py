import json
import re
import unicodedata
import os

def normalize_text(text):
    if not text:
        return ""
    return unicodedata.normalize('NFC', str(text)).strip()

def parse_chi_muc(chi_muc_str):
    if not chi_muc_str:
        return {}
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
    return (
        d.get('Phần'), d.get('Chương'), d.get('Mục'), 
        d.get('Tiểu mục'), d.get('Điều'), d.get('khoản'), d.get('điểm')
    )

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
    
    # 1. Trích xuất Khoản, Điều, Chương như cũ
    khoan_match = re.search(r'khoản\s+(\d+)', text, re.IGNORECASE)
    khoan = khoan_match.group(1) if khoan_match else None
    
    dieu_match = re.search(r'Điều\s+(\d+)', text, re.IGNORECASE)
    dieu = dieu_match.group(1) if dieu_match else None
    
    chuong_match = re.search(r'Chương\s+([IVXLCDM]+)', text, re.IGNORECASE)
    chuong = chuong_match.group(1) if chuong_match else None
    
    # 2. XỬ LÝ ĐIỂM (DIEMS) - ĐÃ SỬA LỖI NÂNG CẤP
    diems = []
    # Tìm vị trí bắt đầu của cụm "điểm " hoặc "các điểm "
    diem_start_match = re.search(r'\b(?:các\s+)?điểm\s+', text, re.IGNORECASE)
    
    if diem_start_match:
        start_idx = diem_start_match.end()
        remaining_text = text[start_idx:]
        
        # Thiết lập "bức tường chặn" (Stop Words) để khoanh vùng phân đoạn chứa danh sách điểm
        # Tránh quét tràn sang các từ đứng độc lập phía sau như chữ "y" trong "y tế"
        stop_match = re.search(r'\b(khoản|Điều|Chương|quy\s+định|về|của|tại|[-;.,\n])', remaining_text, re.IGNORECASE)
        
        # Nếu tìm thấy từ khóa chặn, ta chỉ cắt lấy phần text trước từ khóa đó
        sub_text = remaining_text[:stop_match.start()] if stop_match else remaining_text
        
        # Giờ mới an tâm nhặt toàn bộ ký tự đơn lẻ (a, b, c, đ...) trong vùng an toàn sub_text
        found = re.findall(r'\b([a-zđ])\b', sub_text, re.IGNORECASE)
        if found:
            diems = [d.lower() for d in found]
            
    return {'Chương': chuong, 'Điều': dieu, 'khoản': khoan, 'diems': diems}

def scan_text_for_references(text):
    text = normalize_text(text)
    pattern = r'(?:điểm\s+([a-zđ])\s+)?(?:khoản\s+(\d+)\s+)?Điều\s+(\d+)'
    matches = re.finditer(pattern, text, re.IGNORECASE)
    refs = []
    
    for m in matches:
        diem = m.group(1)
        khoan = m.group(2)
        dieu = m.group(3)
        
        start, end = m.span()
        following_text = text[end:end+50].lower()
        
        doc_hint = None
        if "luật" in following_text:
            doc_hint = "luat"
        elif "nghị định" in following_text:
            doc_hint = "nd"
            
        refs.append({
            'điểm': diem.lower() if diem else None,
            'khoản': khoan if khoan else None,
            'Điều': dieu,
            'doc_hint': doc_hint
        })
    return refs

def get_content_with_children(target_ctx, map_components):
    target_tuple = make_tuple_key(target_ctx)
    results = {}
    
    for key, val in map_components.items():
        is_match = True
        for i in range(7):
            if target_tuple[i] is not None and key[i] != target_tuple[i]:
                is_match = False
                break
        if is_match:
            results[key] = val
            
    return results

def deep_resolve_references(content, host_source, map_nd, parent_nd, map_luat, parent_luat, exclude_dieu=None, depth=0, max_depth=1):
    """Hàm đệ quy thông minh: Có thêm tham số exclude_dieu để phá vỡ vòng lặp vô hạn"""
    if depth >= max_depth:
        return content
        
    nested_refs = scan_text_for_references(content)
    if not nested_refs:
        return content
        
    sub_lines = []
    seen_sub_keys = set()
    
    for ref in nested_refs:
        # CHỐNG TỰ LẶP: Nếu tham chiếu bên trong lại trỏ về chính cái Điều đang xử lý ở tầng cha thì bỏ qua
        if exclude_dieu and ref['Điều'] == exclude_dieu:
            continue
            
        if ref['doc_hint'] == 'luat':
            tgt_source = 'luat'
            tgt_map = map_luat
            tgt_parents = parent_luat
            prefix = "[Luật KBCB]"
        elif ref['doc_hint'] == 'nd':
            tgt_source = 'nd'
            tgt_map = map_nd
            tgt_parents = parent_nd
            prefix = "[Nghị định]"
        else:
            tgt_source = host_source
            tgt_map = map_luat if host_source == 'luat' else map_nd
            tgt_parents = parent_luat if host_source == 'luat' else parent_nd
            prefix = "[Luật KBCB]" if host_source == 'luat' else "[Nghị định]"
            
        ctx_sub = {k: None for k in ['Phần', 'Chương', 'Mục', 'Tiểu mục', 'Điều', 'khoản', 'điểm']}
        ctx_sub['Điều'] = ref['Điều']
        ctx_sub['khoản'] = ref['khoản']
        ctx_sub['điểm'] = ref['điểm']
        
        if ref['Điều'] in tgt_parents:
            for k, v in tgt_parents[ref['Điều']].items():
                ctx_sub[k] = v
                
        matched_sub_items = get_content_with_children(ctx_sub, tgt_map)
        
        for m_key, m_content in matched_sub_items.items():
            if m_key in seen_sub_keys:
                continue
            seen_sub_keys.add(m_key)
            
            sub_ctx_dict = {
                'Phần': m_key[0], 'Chương': m_key[1], 'Mục': m_key[2],
                'Tiểu mục': m_key[3], 'Điều': m_key[4], 'khoản': m_key[5], 'điểm': m_key[6]
            }
            sub_cm_str = format_context_to_str(sub_ctx_dict)
            
            m_content_clean = m_content.replace('\n', ' ')
            sub_lines.append(f"\n  ↳ [THAM CHIẾU CON] - {prefix} - [{sub_cm_str}]: {m_content_clean}")
            
    if sub_lines:
        return content + "".join(sub_lines)
    return content

def build_lookup_maps(data):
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
    return map_components, map_parents

def main():
    path_nghi_dinh_input = '/workspace/anlk/Luat_Y_Te/data/processed/NghiDinh96_extracted.json'
    path_luat_input = '/workspace/anlk/Luat_Y_Te/data/processed/LuatKhamBenhChuaBenh2023_Bo_sung_Tham_Chieu.json'
    path_output = '/workspace/anlk/Luat_Y_Te/data/processed/NghiDinh96_Bo_sung_Tham_Chieu.json'
    
    if not os.path.exists(path_nghi_dinh_input) or not os.path.exists(path_luat_input):
        print("Lỗi: Không tìm thấy file đầu vào!")
        return

    with open(path_nghi_dinh_input, 'r', encoding='utf-8') as f:
        data_nd = json.load(f)
    map_nd, parent_nd = build_lookup_maps(data_nd)
    
    with open(path_luat_input, 'r', encoding='utf-8') as f:
        data_luat = json.load(f)
    map_luat, parent_luat = build_lookup_maps(data_luat)

    print("Đang chạy thuật toán tối ưu hóa khử trùng lặp đệ quy...")
    
    for item in data_nd:
        current_chi_muc = normalize_text(item.get('Chi_Muc', ''))
        if not current_chi_muc: continue
            
        curr_parsed = parse_chi_muc(current_chi_muc)
        danh_sach_tc = item.get('Danh_Sach_Tham_Chieu', [])
        
        if not danh_sach_tc: continue
            
        for ref in danh_sach_tc:
            van_ban_tc = normalize_text(ref.get('Van_Ban_Tham_Chieu', ''))
            noi_dung_tx = normalize_text(ref.get('Noi_Dung_Trich_Xuat', ''))
            
            is_cross_ref = "luật khám bệnh" in van_ban_tc.lower() or "luật khám bệnh" in noi_dung_tx.lower()
            
            target_map = map_luat if is_cross_ref else map_nd
            target_parents = parent_luat if is_cross_ref else parent_nd
            prefix_source = "[Luật KBCB]" if is_cross_ref else "[Nghị định]"
            
            contexts_to_check = []
            
            # --- BÓC TÁCH CÁC ĐIỀU TUYỆT ĐỐI ---
            absolute_dieus = re.findall(r'Điều\s+(\d+)', noi_dung_tx, re.IGNORECASE)
            if absolute_dieus:
                for d_num in absolute_dieus:
                    ctx_abs = {k: None for k in ['Phần', 'Chương', 'Mục', 'Tiểu mục', 'Điều', 'khoản', 'điểm']}
                    ctx_abs['Điều'] = d_num
                    
                    if d_num in target_parents:
                        for k, v in target_parents[d_num].items(): ctx_abs[k] = v
                            
                    khoan_truoc = re.search(r'khoản\s+(\d+)\s+(?:của\s+)?Điều\s+' + d_num, noi_dung_tx, re.IGNORECASE)
                    khoan_sau = re.search(r'Điều\s+' + d_num + r'\s+khoản\s+(\d+)', noi_dung_tx, re.IGNORECASE)
                    
                    if khoan_truoc: ctx_abs['khoản'] = khoan_truoc.group(1)
                    elif khoan_sau: ctx_abs['khoản'] = khoan_sau.group(1)
                    
                    ctx_abs['tag_type'] = 'absolute'
                    contexts_to_check.append(ctx_abs)
            
            # --- XỬ LÝ NGỮ CẢNH NỘI BỘ ---
            is_local = not is_cross_ref and any(kw in van_ban_tc.lower() for kw in ["khoản này", "điều này", "chương này"])
            if is_local or (not absolute_dieus and not is_cross_ref):
                ctx_local = {
                    'Phần': curr_parsed.get('Phần'), 'Chương': curr_parsed.get('Chương'),
                    'Mục': curr_parsed.get('Mục'), 'Tiểu mục': curr_parsed.get('Tiểu mục'),
                    'Điều': curr_parsed.get('Điều'), 'khoản': curr_parsed.get('khoản'), 'điểm': curr_parsed.get('điểm')
                }
                if "điều này" in van_ban_tc.lower():
                    ctx_local['khoản'] = None; ctx_local['điểm'] = None
                elif "chương này" in van_ban_tc.lower():
                    ctx_local['Mục'] = ctx_local['Tiểu mục'] = ctx_local['Điều'] = ctx_local['khoản'] = ctx_local['điểm'] = None
                
                nd_elements = extract_elements(noi_dung_tx)
                if nd_elements['khoản'] and not absolute_dieus:
                    ctx_local['khoản'] = nd_elements['khoản']
                
                target_diems = nd_elements['diems'] if nd_elements['diems'] else [None]
                for d in target_diems:
                    ctx_final_local = ctx_local.copy()
                    if d: ctx_final_local['điểm'] = d
                    ctx_final_local['tag_type'] = 'local'
                    contexts_to_check.append(ctx_final_local)
            
            # --- TRA CỨU VÀ GỘP KẾT QUẢ ---
            results_abs = []
            results_local = []
            seen_keys = set()
            
            for ctx in contexts_to_check:
                tag_type = ctx.pop('tag_type', None) 
                matched_items = get_content_with_children(ctx, target_map)
                
                for match_key, content in matched_items.items():
                    if match_key in seen_keys: continue
                    seen_keys.add(match_key)
                    
                    match_ctx = {
                        'Phần': match_key[0], 'Chương': match_key[1], 'Mục': match_key[2],
                        'Tiểu mục': match_key[3], 'Điều': match_key[4], 'khoản': match_key[5], 'điểm': match_key[6]
                    }
                    target_cm_str = format_context_to_str(match_ctx)
                    
                    # 🌟 ĐOẠN KHẮC PHỤC CHÍNH: Truyền số Điều vào biến exclude_dieu (ví dụ: match_key[4] = '5')
                    current_host_source = 'luat' if is_cross_ref else 'nd'
                    content_expanded = deep_resolve_references(
                        content, current_host_source, 
                        map_nd, parent_nd, map_luat, parent_luat, 
                        exclude_dieu=match_key[4], 
                        depth=0, max_depth=1
                    )
                    
                    formatted_str = f"{prefix_source} - [{target_cm_str}]: {content_expanded}"
                    if tag_type == 'absolute': results_abs.append(formatted_str)
                    else: results_local.append(formatted_str)
            
            # Trộn văn bản đầu ra
            if results_abs and results_local:
                tx_lower = noi_dung_tx.lower()
                connector = "\n"
                if "trừ các trường hợp" in tx_lower or "trừ trường hợp" in tx_lower:
                    connector = ". Trừ các trường hợp quy định tại \n"
                elif "đồng thời" in tx_lower: connector = "\nĐồng thời:\n"
                elif "và" in tx_lower: connector = "\nVà:\n"
                ref['Noi_Dung_Tham_Chieu'] = "\n".join(results_abs) + connector + "\n".join(results_local)
            elif results_abs: ref['Noi_Dung_Tham_Chieu'] = "\n".join(results_abs)
            elif results_local: ref['Noi_Dung_Tham_Chieu'] = "\n".join(results_local)
            else: ref['Noi_Dung_Tham_Chieu'] = "Không tìm thấy nội dung tham chiếu trong các văn bản."

    with open(path_output, 'w', encoding='utf-8') as f:
        json.dump(data_nd, f, ensure_ascii=False, indent=4)
    print(f"Hoàn tất cấu trúc sạch! Đã lưu tại: {path_output}")

if __name__ == '__main__':
    main()
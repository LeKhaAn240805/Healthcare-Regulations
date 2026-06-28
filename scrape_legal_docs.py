"""
Comprehensive legal document scraper for Vietnamese healthcare laws.

Workflow:
  Step 1: Scrape chinhphu.vn → document list (symbol, date, title)
           Saves to: chinhphu_doc_list.json
  Step 2: Search thuvienphapluat.vn via Playwright to get document URLs
           Extracts full text content → saves to data2651/

Output directory structure:
  data2651/
    NQ-CP/   ← Nghị quyết của Chính phủ
      2000/
      ...
      2026/
    NĐ-CP/   ← Nghị định
    QH/      ← Luật / Nghị quyết Quốc hội
    TT-BYT/  ← Thông tư Bộ Y tế
"""

import os
import re
import sys
import json
import time
import argparse
from urllib.parse import quote
from playwright.sync_api import sync_playwright

# ── Encoding ─────────────────────────────────────────────────────────────────
sys.stdout.reconfigure(encoding="utf-8")

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "data2651")
DOC_LIST_FILE = os.path.join(SCRIPT_DIR, "chinhphu_doc_list.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
KEYWORDS = ["NQ-CP", "NĐ-CP", "QH", "TT-BYT"]
YEARS = list(range(2000, 2027))

KW_FOLDER = {
    "NQ-CP": "NQ-CP",
    "NĐ-CP": "NĐ-CP",
    "QH": "QH",
    "TT-BYT": "TT-BYT",
}

TVPL_CONTENT_SELECTOR = 'div[id$="_divNoiDung"]'

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 – Scrape document list from chinhphu.vn
# ─────────────────────────────────────────────────────────────────────────────

def scrape_chinhphu_list(years=None, keywords=None):
    years = years or YEARS
    keywords = keywords or KEYWORDS
    url = "https://chinhphu.vn/he-thong-van-ban"
    results = {kw: {} for kw in keywords}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        for kw in keywords:
            for year in years:
                print(f"  [{kw}] {year} ... ", end="", flush=True)
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=15000)
                    time.sleep(1.5)

                    page.select_option(
                        'select[id$="drdDocCategory"]', label="Y tế - Sức khỏe", timeout=5000
                    )
                    time.sleep(0.8)

                    page.select_option(
                        'select[id$="drdDocOrg"]', label="-- Tất cả --", timeout=5000
                    )
                    time.sleep(0.5)

                    page.select_option(
                        'select[id$="drdRecordPerPage"]', label="100", timeout=5000
                    )
                    time.sleep(1.0)

                    page.select_option(
                        'select[id$="drdDocYear"]', label=str(year), timeout=5000
                    )
                    time.sleep(1.0)

                    page.fill('input[id$="txtSearchKeyword"]', kw)
                    time.sleep(0.5)

                    page.click('input[id$="btnSearch"]', timeout=5000)
                    page.wait_for_timeout(3000)

                    table = page.query_selector('table[id$="grvDocument"]')
                    if not table:
                        print("no table.")
                        continue

                    rows = table.query_selector_all("tr")
                    if len(rows) <= 1:
                        print("no rows.")
                        continue

                    year_docs = []
                    for row in rows[1:]:
                        tds = row.query_selector_all("td")
                        if len(tds) < 3:
                            continue

                        so_ky_hieu = tds[0].inner_text().strip()
                        ngay_ban_hanh = tds[1].inner_text().strip()

                        trich_yeu = ""
                        chinhphu_link = ""
                        attachments = []

                        for a in tds[2].query_selector_all("a"):
                            text = a.inner_text().strip()
                            href = a.get_attribute("href") or ""
                            if text == "Tài liệu đính kèm":
                                if href and not href.startswith("http"):
                                    href = "https://datafiles.chinhphu.vn" + href
                                attachments.append(href)
                            else:
                                trich_yeu = text
                                if href and not href.startswith("http"):
                                    href = "https://chinhphu.vn" + href
                                chinhphu_link = href

                        if not trich_yeu:
                            trich_yeu = tds[2].inner_text().replace(
                                "Tài liệu đính kèm", "").strip()

                        year_docs.append({
                            "symbol": so_ky_hieu,
                            "date": ngay_ban_hanh,
                            "title": trich_yeu,
                            "chinhphu_link": chinhphu_link,
                            "attachments": attachments,
                        })

                    results[kw][str(year)] = year_docs
                    print(f"got {len(year_docs)} docs.")

                except Exception as e:
                    print(f"error: {e}")

    return results


def save_doc_list(results, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved document list to {path}")


def load_doc_list(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 – Scrape thuvienphapluat.vn via Playwright
# ─────────────────────────────────────────────────────────────────────────────

def sanitize_filename(name):
    return re.sub(r'[\\/*?:"<>|]', "_", name)


def clean_document_text(text):
    """
    Clean up raw document text from TVPL:
    - Remove navigation tabs (Thuộc tính, Nội dung, Văn bản gốc/PDF, Lược đồ, ...)
    - Remove "Văn bản liên quan" and all related document entries
    - Stop at trailing page numbers
    - Normalize whitespace
    """
    lines = text.split("\n")
    cleaned = []
    skip_related = False

    for line in lines:
        stripped = line.strip()

        # Skip navigation tabs
        if stripped in (
            "Thuộc tính", "Nội dung", "Văn bản gốc/PDF",
            "Lược đồ", "Liên quan hiệu lực", "Liên quan nội dung",
            "Tải về", "MỤC LỤC VĂN BẢN", "Tiếng Anh",
        ):
            continue

        # Skip blank lines at very top
        if stripped in ("", " ", "  ") and len(cleaned) < 3:
            continue

        # Start of related documents section
        if "Văn bản liên quan" in stripped:
            skip_related = True
            continue

        # Skip numbered related doc entries
        if skip_related:
            if stripped and stripped[0].isdigit():
                continue
            if stripped == "":
                continue
            if stripped in (
                "Tiếng Anh", "Lược đồ", "Liên quan hiệu lực",
                "Tải về", "Ban hành:", "Hiệu lực:",
                "Tình trạng:", "Cập nhật:",
            ):
                continue
            skip_related = False

        # Stop at footer nav
        if stripped in ("Lưu trữ", "Ghi chú", "Ý kiến"):
            break

        # Stop at trailing page numbers like "2.051"
        if re.match(r"^\d+\.\d+$", stripped):
            break

        cleaned.append(line)

    result = "\n".join(cleaned)
    result = re.sub(r"[ \t]+", " ", result)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def tvpl_extract_content(page, url):
    """Navigate to TVPL document page and extract full text."""
    page.goto(url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(5000)

    content_el = page.query_selector(TVPL_CONTENT_SELECTOR)
    if not content_el:
        return ""

    text = content_el.inner_text()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _ensure_on_tvpl_homepage(page, max_retries=3):
    """
    Navigate to TVPL homepage and wait for the search input to be ready.
    Returns True if ready, False otherwise.
    Handles Cloudflare/registration redirects.
    """
    for attempt in range(max_retries):
        page.goto("https://thuvienphapluat.vn/", wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(3000)

        # Check if search input exists
        search_input = page.query_selector("#txtKeyWord")
        if search_input:
            return True

        # Check if redirected to registration/login page
        current_url = page.url
        current_title = page.title()
        if "/dangky" in current_url or "/dangnhap" in current_url or \
           "đăng ký" in current_title.lower() or "đăng nhập" in current_title.lower():
            # Try clicking cancel or going back
            try:
                page.keyboard.press("Escape")
                page.wait_for_timeout(1000)
            except Exception:
                pass

        page.wait_for_timeout(2000)

    return False


def tvpl_search_find_url(page, symbol):
    """
    Use TVPL's search box to find the document URL.
    Returns the best matching URL or None.
    """
    if not _ensure_on_tvpl_homepage(page):
        return None

    try:
        page.fill("#txtKeyWord", symbol)
    except Exception:
        if not _ensure_on_tvpl_homepage(page):
            return None
        page.fill("#txtKeyWord", symbol)

    page.wait_for_timeout(300)
    page.click("#btnKeyWordHome")
    page.wait_for_timeout(5000)

    all_links = page.query_selector_all("a[href*='/van-ban/']")

    symbol_normalized = symbol.upper().replace(" ", "").replace("/", "")
    symbol_parts = symbol.upper().split("/")

    for link in all_links:
        href = link.get_attribute("href") or ""
        text = link.inner_text() or ""

        if "/van-ban/" not in href or ".aspx" not in href or "tab=" in href:
            continue

        combined = (href + text).upper()
        if not all(p in combined for p in symbol_parts if p):
            continue

        href_norm = href.upper().replace(" ", "").replace("/", "")
        if symbol_normalized in href_norm:
            return href

    # Fallback: any partial match
    for link in all_links:
        href = link.get_attribute("href") or ""
        text = link.inner_text() or ""
        if "/van-ban/" in href and ".aspx" in href and "tab=" not in href:
            combined = (href + text).upper()
            if all(p in combined for p in symbol_parts if p):
                return href

    return None


def scrape_document_from_tvpl(page, symbol, title, year, folder):
    """
    Search TVPL and extract full text for one document.
    Saves to data2651/{folder}/{year}/{sanitized_symbol}.txt
    Returns True if saved, False otherwise.
    """
    safe_symbol = sanitize_filename(symbol)
    out_dir = os.path.join(OUTPUT_DIR, folder, year)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{safe_symbol}.txt")

    if os.path.exists(out_path):
        return True

    doc_url = tvpl_search_find_url(page, symbol)
    if not doc_url:
        return False

    text = tvpl_extract_content(page, doc_url)
    if not text or len(text) < 200:
        return False

    cleaned_text = clean_document_text(text)

    header = (
        f"Số ký hiệu: {symbol}\n"
        f"Năm: {year}\n"
        f"Tiêu đề: {title}\n"
        f"Nguồn: {doc_url}\n"
        f"{'=' * 60}\n\n"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write(cleaned_text)

    return True


def process_all_documents(doc_list_path=None, resume=False):
    doc_list_path = doc_list_path or DOC_LIST_FILE
    results = load_doc_list(doc_list_path)

    total = 0
    saved = 0
    skipped = 0

    progress_file = os.path.join(SCRIPT_DIR, "scrape_progress.json")
    if resume and os.path.exists(progress_file):
        with open(progress_file, "r", encoding="utf-8") as f:
            done = json.load(f)
    else:
        done = {}

    def mark_done(symbol, year, kw):
        key = f"{kw}|{year}|{symbol}"
        done[key] = True
        with open(progress_file, "w", encoding="utf-8") as f:
            json.dump(done, f)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        for kw, years_data in results.items():
            folder = KW_FOLDER.get(kw, kw)
            for year, docs in years_data.items():
                if not docs:
                    continue
                for doc in docs:
                    total += 1
                    symbol = doc.get("symbol", "")
                    title = doc.get("title", "")
                    if not symbol:
                        continue

                    key = f"{kw}|{year}|{symbol}"
                    if resume and key in done:
                        skipped += 1
                        continue

                    print(f"[{folder}/{year}] {symbol} ... ", end="", flush=True)

                    try:
                        ok = scrape_document_from_tvpl(page, symbol, title, year, folder)
                        mark_done(symbol, year, kw)
                        if ok:
                            saved += 1
                            print("OK")
                        else:
                            print("NOT FOUND")
                        time.sleep(2)
                    except Exception as e:
                        print(f"ERROR: {e}")
                        try:
                            page.close()
                            page = browser.new_page()
                        except Exception:
                            pass

        browser.close()

    if os.path.exists(progress_file):
        os.remove(progress_file)

    print(f"\nDone. Total: {total}, Saved: {saved}, Already done: {skipped}")


# ─────────────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────────────

def run_full_pipeline(years=None, keywords=None, resume=False):
    print("=" * 60)
    print("STEP 1: Scrape document list from chinhphu.vn")
    print("=" * 60)
    results = scrape_chinhphu_list(years=years, keywords=keywords)
    save_doc_list(results, DOC_LIST_FILE)

    print()
    print("=" * 60)
    print("STEP 2: Scrape full text from thuvienphapluat.vn")
    print("=" * 60)
    process_all_documents(resume=resume)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Scrape Vietnamese legal documents from chinhphu.vn + thuvienphapluat.vn"
    )
    parser.add_argument(
        "--step", choices=["1", "2", "all"], default="all",
        help="1=scrape list only, 2=scrape content, all=both"
    )
    parser.add_argument(
        "--years", type=str, default="2000-2026",
        help="Year range, e.g. 2020-2024 or 2023"
    )
    parser.add_argument(
        "--keywords", type=str, default="NQ-CP,NĐ-CP,QH,TT-BYT",
        help="Comma-separated keywords"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from last checkpoint (Step 2)"
    )
    args = parser.parse_args()

    if "-" in args.years:
        start, end = args.years.split("-")
        years = list(range(int(start), int(end) + 1))
    else:
        years = [int(args.years)]

    keywords = args.keywords.split(",")

    if args.step == "1":
        results = scrape_chinhphu_list(years=years, keywords=keywords)
        save_doc_list(results, DOC_LIST_FILE)
    elif args.step == "2":
        process_all_documents(resume=args.resume)
    else:
        run_full_pipeline(years=years, keywords=keywords, resume=args.resume)

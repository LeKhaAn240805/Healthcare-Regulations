/* ── app.js — Frontend for LuatY-te Legal RAG System ──────────────────── */

const API_BASE = '';   // same origin

let conversationHistory = [];
let allArticles = [];
let allFaqs = [];

// ── Init ─────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  checkHealth();
  loadArticles();
  loadFaqs();
  loadStats();
});

// ── Health Check ─────────────────────────────────────────────────────────

async function checkHealth() {
  const statusEl = document.getElementById('sysStatus');
  const dotEl = document.querySelector('.badge-dot');
  try {
    const res = await fetch(`${API_BASE}/health`);
    const data = await res.json();
    if (data.status === 'ok') {
      statusEl.textContent = `San sang (${data.total_documents} tai lieu)`;
      dotEl.style.background = 'var(--success)';
    } else {
      statusEl.textContent = 'Index chua duoc tao';
      dotEl.style.color = 'var(--warning)';
      dotEl.style.background = 'var(--warning)';
    }
  } catch {
    statusEl.textContent = 'Khong ket noi duoc';
    dotEl.style.color = 'var(--danger)';
    dotEl.style.background = 'var(--danger)';
    dotEl.style.animation = 'none';
  }
}

// ── Tab Switching ─────────────────────────────────────────────────────────

function switchTab(name) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById(`tab-${name}`).classList.add('active');

  const navMap = { chat: 'Chat', articles: 'Articles', faq: 'Faq', stats: 'Stats' };
  const navEl = document.getElementById(`nav${navMap[name]}`);
  if (navEl) navEl.classList.add('active');

  if (window.innerWidth < 769) closeSidebar();
}

// ── Sidebar (mobile) ──────────────────────────────────────────────────────

function openSidebar() {
  document.getElementById('sidebar').classList.add('open');
  document.getElementById('overlay').classList.add('open');
}
function closeSidebar() {
  document.getElementById('sidebar').classList.remove('open');
  document.getElementById('overlay').classList.remove('open');
}

// ── Chat ──────────────────────────────────────────────────────────────────

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 140) + 'px';
}

function sendQuick(text) {
  document.getElementById('questionInput').value = text;
  sendMessage();
}

async function sendMessage() {
  const input = document.getElementById('questionInput');
  const scopeFilter = document.getElementById('scopeFilter');
  const question = input.value.trim();
  if (!question) return;

  input.value = '';
  input.style.height = 'auto';

  const sendBtn = document.getElementById('sendBtn');
  sendBtn.disabled = true;

  const welcome = document.getElementById('welcomeMsg');
  if (welcome) welcome.remove();

  appendMessage('user', question);
  const botMsg = appendTyping();

  try {
    const res = await fetch(`${API_BASE}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        history: conversationHistory.slice(-10),
        filter_type: scopeFilter ? scopeFilter.value : 'all',
      }),
    });

    if (!res.ok) throw new Error('Loi server');

    const data = await res.json();

    conversationHistory.push({ role: 'user', content: question });
    conversationHistory.push({ role: 'assistant', content: data.answer });

    replaceTyping(botMsg, data.answer, data.sources || [], data.duration_ms);
  } catch (err) {
    replaceTypingError(botMsg, 'Da xay ra loi. Vui long thu lai.');
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

function appendMessage(role, text) {
  const container = document.getElementById('chatContainer');
  const div = document.createElement('div');
  div.className = `message ${role}-message`;

  if (role === 'user') {
    div.innerHTML = `
      <div class="avatar user-avatar">T</div>
      <div class="bubble"><p>${escapeHtml(text)}</p></div>`;
  } else {
    div.innerHTML = `
      <div class="avatar bot-avatar">
        <svg width="18" height="18" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M16 6C10.477 6 6 10.477 6 16s4.477 10 10 10 10-4.477 10-10S21.523 6 16 6z" fill="#2563eb" fill-opacity="0.2"/>
          <path d="M16 8v8l5 3" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M10 16h12M10 20h8" stroke="#2563eb" stroke-width="2" stroke-linecap="round"/>
        </svg>
      </div>
      <div class="bubble"><p>${markdownLite(text)}</p></div>`;
  }

  container.appendChild(div);
  scrollToBottom();
  return div;
}

function appendTyping() {
  const container = document.getElementById('chatContainer');
  const div = document.createElement('div');
  div.className = 'message bot-message';
  div.innerHTML = `
    <div class="avatar bot-avatar">
      <svg width="18" height="18" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M16 6C10.477 6 6 10.477 6 16s4.477 10 10 10 10-4.477 10-10S21.523 6 16 6z" fill="#2563eb" fill-opacity="0.2"/>
        <path d="M16 8v8l5 3" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M10 16h12M10 20h8" stroke="#2563eb" stroke-width="2" stroke-linecap="round"/>
      </svg>
    </div>
    <div class="bubble"><div class="typing-dots"><span></span><span></span><span></span></div></div>`;
  container.appendChild(div);
  scrollToBottom();
  return div;
}

function replaceTyping(msgEl, answer, sources, durationMs) {
  const bubble = msgEl.querySelector('.bubble');
  bubble.innerHTML = '';

  let thinkContent = '';
  let mainText = answer;
  let thinkHtml = '';

  if (answer.includes('</think>')) {
    const parts = answer.split('</think>');
    thinkContent = parts[0].replace(/<think>/gi, '').trim();
    mainText = parts.slice(1).join('</think>').trim();
  } else if (answer.includes('<think>')) {
    const parts = answer.split('<think>');
    thinkContent = parts[1].trim();
    mainText = parts[0].trim();
  }

  if (thinkContent) {
    thinkHtml = `
      <details class="ai-thought">
        <summary>🧠 Ban de xem qua trinh AI suy luan</summary>
        <div class="thought-content">${escapeHtml(thinkContent)}</div>
      </details>`;
  }

  const answerDiv = document.createElement('div');
  answerDiv.innerHTML = thinkHtml + markdownLite(mainText);
  bubble.appendChild(answerDiv);

  if (durationMs) {
    const meta = document.createElement('p');
    meta.style.cssText = 'font-size:.72rem;color:#94a3b8;margin-top:8px;';
    meta.textContent = `⏱ ${(durationMs / 1000).toFixed(1)}s`;
    bubble.appendChild(meta);
  }

  /* ── Nguồn tham chiếu — trích dẫn đúng theo retriever trả về ── */
  if (sources && sources.length > 0) {
    const srcBlock = document.createElement('div');
    srcBlock.className = 'sources-block';
    srcBlock.innerHTML = `<p class="sources-title">📚 Nguon tham chieu (${sources.length}):</p>`;

    sources.forEach(src => {
      const item = document.createElement('div');
      item.className = 'source-item';

      // Icon theo type
      const type = src.type || '';
      let icon = '❓';
      if (type === 'law_article')    icon = '📜';
      else if (type === 'decree_article') icon = '📘';
      else if (type === 'thongtu_article') icon = '📗';

      // Label: đúng như _build_sources trả về
      const label = src.label || src.source_label || '';
      // Chapter: đúng như _build_sources trả về
      const chapter = src.chapter || '';
      // Điểm relevance
      const scorePct = src.score ? `<span class="score-badge">${(src.score * 100).toFixed(0)}%</span>` : '';

      item.innerHTML = `
        <span class="source-icon">${icon}</span>
        <div style="flex:1;min-width:0;">
          <div class="source-label">${escapeHtml(label)}</div>
          ${chapter ? `<div class="source-sub">${escapeHtml(chapter)}</div>` : ''}
          ${src.source_url ? `<a class="source-url" href="${escapeHtml(src.source_url)}" target="_blank" rel="noopener">Xem nguon</a>` : ''}
        </div>
        ${scorePct}`;

      // Click mở modal điều luật nếu có article_num
      if (src.article_num && (type === 'law_article' || type === 'decree_article' || type === 'thongtu_article')) {
        const docCode = src.doc_code || (type === 'law_article' ? 'law_2023' : type === 'decree_article' ? 'decree_96_2023' : 'thongtu_32');
        item.style.cursor = 'pointer';
        item.onclick = () => openArticleModal(src.article_num, docCode);
      }

      srcBlock.appendChild(item);
    });

    bubble.appendChild(srcBlock);
  }

  scrollToBottom();
}

function replaceTypingError(msgEl, text) {
  const bubble = msgEl.querySelector('.bubble');
  bubble.className = 'bubble error-bubble';
  bubble.textContent = text;
  scrollToBottom();
}

function clearChat() {
  conversationHistory = [];
  const container = document.getElementById('chatContainer');
  container.innerHTML = '';
  const welcomeHtml = `
    <div class="message bot-message" id="welcomeMsg">
      <div class="avatar bot-avatar">
        <svg width="18" height="18" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M16 6C10.477 6 6 10.477 6 16s4.477 10 10 10 10-4.477 10-10S21.523 6 16 6z" fill="#2563eb" fill-opacity="0.2"/>
          <path d="M16 8v8l5 3" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M10 16h12M10 20h8" stroke="#2563eb" stroke-width="2" stroke-linecap="round"/>
        </svg>
      </div>
      <div class="bubble">
        <p><strong>Chat da duoc xoa.</strong> Toi san sang tra loi cau hoi ve Luat 15/2023, ND 96/2023 va TT 32/2023.</p>
      </div>
    </div>`;
  container.innerHTML = welcomeHtml;
}

function scrollToBottom() {
  const c = document.getElementById('chatContainer');
  if (c) c.scrollTop = c.scrollHeight;
}

// ── Articles ───────────────────────────────────────────────────────────────

async function loadArticles() {
  const grid = document.getElementById('articlesGrid');
  try {
    const res = await fetch(`${API_BASE}/articles`);
    if (!res.ok) throw new Error();
    const data = await res.json();
    allArticles = data.articles || [];
    refreshChapterFilter(allArticles);
    renderArticles(allArticles);
  } catch {
    grid.innerHTML = '<div class="loading-spinner">⚠️ Khong tai duoc danh sach dieu luat.</div>';
  }
}

function searchArticles() {
  const q = document.getElementById('articleSearch').value.toLowerCase().trim();
  const source = document.getElementById('articleSourceFilter').value;
  const ch = document.getElementById('chapterFilter').value;

  const filtered = allArticles.filter(a => {
    const matchSource = source === 'all'
      || (source === 'law'      && a.type === 'law_article')
      || (source === 'decree'   && a.type === 'decree_article')
      || (source === 'thongtu'  && a.type === 'thongtu_article');
    const matchChapter = !ch || (a.chapter_num && a.chapter_num === ch);
    const matchSearch = !q
      || (a.article_title   && a.article_title.toLowerCase().includes(q))
      || (a.content_preview && a.content_preview.toLowerCase().includes(q))
      || (a.article_num && String(a.article_num).includes(q));
    return matchSource && matchChapter && matchSearch;
  });

  refreshChapterFilter(allArticles);
  renderArticles(filtered);
}

function refreshChapterFilter(articles) {
  const chapterSelect = document.getElementById('chapterFilter');
  const current = chapterSelect.value;

  chapterSelect.innerHTML = '<option value="">Tat ca chuong</option>';

  const chapterMap = new Map();
  articles.forEach(a => {
    const num = a.chapter_num;
    const title = a.chapter_title || '';
    if (!num) return;
    const key = `${num}::${title}`;
    if (!chapterMap.has(key)) chapterMap.set(key, { num, title });
  });

  const sorted = [...chapterMap.values()].sort((x, y) =>
    (x.num || '').localeCompare(y.num || '', undefined, { numeric: true })
  );

  sorted.forEach(ch => {
    const opt = document.createElement('option');
    opt.value = ch.num;
    const shortTitle = ch.title.length > 42 ? ch.title.substring(0, 42) + '…' : ch.title;
    opt.textContent = `Chuong ${ch.num}: ${shortTitle}`;
    chapterSelect.appendChild(opt);
  });

  const stillExists = [...chapterSelect.options].some(opt => opt.value === current);
  chapterSelect.value = stillExists ? current : '';
}

function renderArticles(articles) {
  const grid = document.getElementById('articlesGrid');
  if (!articles || articles.length === 0) {
    grid.innerHTML = '<div class="loading-spinner">Khong tim thay dieu luat phu hop.</div>';
    return;
  }

  grid.innerHTML = articles.map(a => {
    const badgeClass = a.type === 'decree_article' ? 'decree'
                     : a.type === 'thongtu_article' ? 'thongtu'
                     : 'law';
    const badgeLabel = a.type === 'decree_article'  ? 'ND 96'
                     : a.type === 'thongtu_article'  ? 'TT 32'
                     : 'LUAT 15';
    const docCode = a.doc_code || (a.type === 'decree_article' ? 'decree_96_2023'
                   : a.type === 'thongtu_article' ? 'thongtu_32'
                   : 'law_2023');
    const keywordsHtml = (a.keywords && a.keywords.length > 0)
      ? `<div class="article-keywords">${a.keywords.slice(0, 4).map(k => `<span class="keyword-tag">${escapeHtml(k)}</span>`).join('')}</div>`
      : '';

    return `
      <div class="article-card" onclick="openArticleModal(${a.article_num}, '${docCode.replace(/'/g, '&#39;')}')">
        <div class="article-meta-row">
          <div class="article-num">Dieu ${a.article_num || '?'}</div>
          <div class="article-source-badge ${badgeClass}">${badgeLabel}</div>
        </div>
        <div class="article-title">${escapeHtml(a.article_title || '')}</div>
        <div class="article-docname"><strong>${escapeHtml(a.doc_name || '')}</strong></div>
        <div class="article-chapter">Chuong ${escapeHtml(a.chapter_num || '')} – ${escapeHtml(a.chapter_title || '')}${a.section_title ? ` › ${escapeHtml(a.section_title)}` : ''}</div>
        <div class="article-preview">${escapeHtml(a.content_preview || '')}</div>
        ${keywordsHtml}
      </div>`;
  }).join('');
}

async function openArticleModal(articleNum, docCode) {
  const modal = document.getElementById('articleModal');
  const content = document.getElementById('modalContent');
  content.innerHTML = '<div class="loading-spinner">⏳ Dang tai…</div>';
  modal.classList.add('open');
  document.body.style.overflow = 'hidden';

  try {
    let source = 'law';
    if (docCode && docCode.includes('decree')) source = 'decree';
    else if (docCode && (docCode.includes('thongtu') || docCode.includes('tt32'))) source = 'thongtu';

    const res = await fetch(`${API_BASE}/articles/${source}/${articleNum}`);
    if (!res.ok) throw new Error('Khong tim thay');

    const a = await res.json();
    const sourceTitle = source === 'decree' ? 'ND 96/2023/ND-CP'
                     : source === 'thongtu' ? 'TT 32/2023/TT-BYT'
                     : 'Luat 15/2023/QH15';

    content.innerHTML = `
      <div class="modal-article-num">Dieu ${a.article_num}</div>
      <div class="modal-article-title">${escapeHtml(a.article_title || '')}</div>
      <div class="modal-chapter">
        ${sourceTitle}<br/>
        ${escapeHtml(a.chapter_title || '')} — Chuong ${a.chapter_num || ''}
        ${a.section_title ? ` › ${escapeHtml(a.section_title)}` : ''}
      </div>
      <div class="modal-content">${escapeHtml(a.content || '')}</div>
      ${a.source_url ? `<div class="modal-source-url"><a href="${escapeHtml(a.source_url)}" target="_blank" rel="noopener">📄 Xem nguon goc</a></div>` : ''}
      <div style="margin-top:16px;">
        <button onclick="askAboutArticle(${a.article_num}, '${escapeHtml((a.article_title || '').replace(/'/g, '&#39;'))}', '${source}')"
          class="ask-btn">
          💬 Hoi ve dieu nay
        </button>
      </div>`;
  } catch (e) {
    content.innerHTML = `<p style="color:var(--danger)">Loi: ${e.message}</p>`;
  }
}

function closeModal() {
  document.getElementById('articleModal').classList.remove('open');
  document.body.style.overflow = '';
}

function askAboutArticle(num, title, source) {
  closeModal();
  switchTab('chat');
  const scopeFilter = document.getElementById('scopeFilter');
  if (scopeFilter) scopeFilter.value = source;
  const labelMap = { law: 'Luat 15/2023/QH15', decree: 'ND 96/2023/ND-CP', thongtu: 'TT 32/2023/TT-BYT' };
  document.getElementById('questionInput').value =
    `Cho toi biet chi tiet ve Dieu ${num} (${title}) trong ${labelMap[source] || source}?`;
  document.getElementById('questionInput').focus();
}

// ── FAQs ───────────────────────────────────────────────────────────────────

async function loadFaqs() {
  const list = document.getElementById('faqList');
  try {
    const res = await fetch(`${API_BASE}/faqs?limit=200`);
    if (!res.ok) throw new Error();
    const data = await res.json();
    allFaqs = data.faqs || [];
    renderFaqs(allFaqs);
  } catch {
    list.innerHTML = '<div class="loading-spinner">⚠️ Khong tai duoc FAQ.</div>';
  }
}

function searchFAQs() {
  const q = document.getElementById('faqSearch').value.toLowerCase().trim();
  const filtered = !q
    ? allFaqs
    : allFaqs.filter(f =>
        (f.question || '').toLowerCase().includes(q) ||
        (f.answer_preview || '').toLowerCase().includes(q));
  renderFaqs(filtered);
}

function renderFaqs(faqs) {
  const list = document.getElementById('faqList');
  if (!faqs || faqs.length === 0) {
    list.innerHTML = '<div class="loading-spinner">Khong tim thay cau hoi phu hop.</div>';
    return;
  }
  list.innerHTML = faqs.map((f, i) => `
    <div class="faq-item" id="faq-item-${i}">
      <div class="faq-question" onclick="toggleFaq(${i})">
        <span>${escapeHtml(f.question || '')}</span>
        <span class="faq-toggle">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"></polyline></svg>
        </span>
      </div>
      <div class="faq-answer">
        <div class="faq-answer-content">${markdownLite(f.answer_preview || '')}</div>
        ${f.source_url ? `<div class="faq-source-link"><a href="${escapeHtml(f.source_url)}" target="_blank" rel="noopener">📄 Xem nguon goc</a></div>` : ''}
      </div>
    </div>`).join('');
}

function toggleFaq(idx) {
  const item = document.getElementById(`faq-item-${idx}`);
  if (item) item.classList.toggle('open');
}

// ── Stats ──────────────────────────────────────────────────────────────────

async function loadStats() {
  const grid = document.getElementById('statsGrid');
  try {
    const res = await fetch(`${API_BASE}/stats`);
    if (!res.ok) throw new Error();
    const s = await res.json();

    const lawChapterRows = Object.entries((s.chapters && s.chapters.law) || {})
      .map(([ch, cnt]) => `
        <div class="chapter-row">
          <span class="chapter-name">${escapeHtml(ch)}</span>
          <span class="chapter-count">${cnt} dieu</span>
        </div>`).join('');

    const decreeChapterRows = Object.entries((s.chapters && s.chapters.decree) || {})
      .map(([ch, cnt]) => `
        <div class="chapter-row">
          <span class="chapter-name">${escapeHtml(ch)}</span>
          <span class="chapter-count">${cnt} dieu</span>
        </div>`).join('');

    const thongtuChapterRows = Object.entries((s.chapters && s.chapters.thongtu) || {})
      .map(([ch, cnt]) => `
        <div class="chapter-row">
          <span class="chapter-name">${escapeHtml(ch)}</span>
          <span class="chapter-count">${cnt} muc</span>
        </div>`).join('');

    const docSourceRows = (s.doc_sources || []).map(d =>
      `<div class="doc-source-row">
        <span class="doc-source-name">${escapeHtml(d.name || '')}</span>
        <span class="doc-source-count">${d.count || 0} bai</span>
      </div>`
    ).join('');

    grid.innerHTML = `
      <div class="stat-card">
        <div class="stat-card-header"><span class="stat-icon">📜</span><h3>Dieu luat</h3></div>
        <div class="stat-value">${s.law_articles || 0}</div>
        <div class="stat-label">Cac dieu trong Luat 15/2023/QH15</div>
      </div>
      <div class="stat-card">
        <div class="stat-card-header"><span class="stat-icon">📘</span><h3>Dieu nghi dinh</h3></div>
        <div class="stat-value">${s.decree_articles || 0}</div>
        <div class="stat-label">Cac dieu trong ND 96/2023/ND-CP</div>
      </div>
      <div class="stat-card">
        <div class="stat-card-header"><span class="stat-icon">📗</span><h3>Noi dung thong tu</h3></div>
        <div class="stat-value">${s.thongtu_entries || 0}</div>
        <div class="stat-label">Cac muc trong TT 32/2023/TT-BYT</div>
      </div>
      <div class="stat-card">
        <div class="stat-card-header"><span class="stat-icon">❓</span><h3>Cau hoi thuong gap</h3></div>
        <div class="stat-value">${s.faq_entries || 0}</div>
        <div class="stat-label">FAQ tham khao ngoai du lieu phap ly chinh</div>
      </div>
      <div class="stat-card">
        <div class="stat-card-header"><span class="stat-icon">🗄️</span><h3>Tong tai lieu</h3></div>
        <div class="stat-value">${s.total_chunks || 0}</div>
        <div class="stat-label">Tong so tai lieu trong FAISS index</div>
      </div>

      <div class="stat-card" style="grid-column:1/-1;">
        <div class="stat-card-header"><span class="stat-icon">📚</span><h3>Phan bo theo Chuong (Luat 15/2023)</h3></div>
        <div class="chapter-list">${lawChapterRows || '<div class="chapter-row"><span class="chapter-name">Chua co du lieu</span></div>'}</div>
      </div>

      <div class="stat-card" style="grid-column:1/-1;">
        <div class="stat-card-header"><span class="stat-icon">📚</span><h3>Phan bo theo Chuong (ND 96/2023)</h3></div>
        <div class="chapter-list">${decreeChapterRows || '<div class="chapter-row"><span class="chapter-name">Chua co du lieu</span></div>'}</div>
      </div>

      ${thongtuChapterRows ? `
      <div class="stat-card" style="grid-column:1/-1;">
        <div class="stat-card-header"><span class="stat-icon">📚</span><h3>Phan bo theo Muc (TT 32/2023)</h3></div>
        <div class="chapter-list">${thongtuChapterRows}</div>
      </div>` : ''}

      ${docSourceRows ? `
      <div class="stat-card" style="grid-column:1/-1;">
        <div class="stat-card-header"><span class="stat-icon">📖</span><h3>Nguon Du lieu</h3></div>
        <div class="source-list">${docSourceRows}</div>
      </div>` : ''}`;
  } catch {
    grid.innerHTML = '<div class="loading-spinner">⚠️ Khong tai duoc thong ke (Index chua duoc tao?).</div>';
  }
}

// ── Utilities ──────────────────────────────────────────────────────────────

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function markdownLite(text) {
  if (!text) return '';
  return escapeHtml(text)
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/^[•\-]\s+(.+)$/gm, '<li>$1</li>')
    .replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>')
    .replace(/^\d+\.\s+(.+)$/gm, '<li>$1</li>')
    .replace(/\n\n/g, '</p><p>')
    .replace(/\n/g, '<br/>')
    .replace(/^(.+)$/, '<p>$1</p>');
}

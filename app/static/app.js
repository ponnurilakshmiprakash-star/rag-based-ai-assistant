/* ==========================================================================
   Asuna — front-end logic
   Vanilla JS, no build step. Talks to the FastAPI backend in app/main.py.
   ========================================================================== */

(function () {
  'use strict';

  const THREADS_STORAGE_VERSION = 'v2';
  const MAX_FILE_MB = 25;
  const MAX_FILES = 5;
  const SPINES = ['#e07a4d', '#7f9d86', '#d4a54b', '#7a95b5', '#c76b64', '#9b86b8'];
  const MODE_NAMES = { concise: 'Brief', balanced: 'Balanced', deep: 'Deep dive' };
  const HIGHLIGHT_STOP = new Set(
    'about after again against also among and are because been before being between both but can could did does doing done down during each from further had has have having here how into its itself just may more most not one only other our over same should some such than that the their them then there these they this those through two under until use used using very was were what when where which while who why will with would you your yours'.split(' ')
  );

  const state = {
    ready: false,
    docs: [],
    totalChunks: 0,
    suggestions: [],
    status: null,
    messages: [],
    activeEvidenceId: null,
    activeCite: null,
    mode: 'balanced',
    streaming: false,
    uploading: false,
    controller: null,
    threads: [],
    currentThreadId: null,
    attachments: [],
    listening: false,
    recognition: null,
    autoRead: false,
    attachMode: false
  };

  let pendingDeleteId = null;
  const AUTH_TOKEN_KEY = 'asuna.auth.token';
  const AUTH_USER_KEY = 'asuna.auth.user';
  state.token = window.localStorage.getItem(AUTH_TOKEN_KEY) || '';
  state.authUser = window.localStorage.getItem(AUTH_USER_KEY) || '';
  state.imageObjectUrls = {};
  try { window.localStorage.removeItem('asuna.threads.v1'); } catch (error) { /* ignore */ }

  function threadsStorageKey() {
    let user = '';
    try { user = window.localStorage.getItem(AUTH_USER_KEY) || ''; } catch (error) { /* ignore */ }
    return 'asuna.threads.' + THREADS_STORAGE_VERSION + (user ? '.' + String(user).toLowerCase() : '');
  }
  if (!state.token) { window.location.replace('/login'); }

  function authHeaders(extra) {
    const h = Object.assign({ 'Content-Type': 'application/json' }, extra || {});
    if (state.token) h['Authorization'] = 'Bearer ' + state.token;
    return h;
  }

  function revokeImageObjectUrls() {
    Object.values(state.imageObjectUrls || {}).forEach(function (objectUrl) {
      try { URL.revokeObjectURL(objectUrl); } catch (error) { /* ignore */ }
    });
    state.imageObjectUrls = {};
  }

  function clearAuthAndRedirect() {
    revokeImageObjectUrls();
    try {
      const keys = Object.keys(window.localStorage);
      keys.forEach(function (key) {
        if (key === 'asuna.threads.v1' || key.indexOf('asuna.threads.') === 0) {
          window.localStorage.removeItem(key);
        }
      });
    } catch (error) { /* ignore */ }
    try { window.localStorage.removeItem(AUTH_TOKEN_KEY); } catch (error) { /* ignore */ }
    try { window.localStorage.removeItem(AUTH_USER_KEY); } catch (error) { /* ignore */ }
    state.token = '';
    state.authUser = '';
    window.location.replace('/login');
  }

  async function fetchImageObjectUrl(url) {
    if (state.imageObjectUrls[url]) return state.imageObjectUrls[url];
    const response = await fetch(url, { headers: state.token ? { 'Authorization': 'Bearer ' + state.token } : {} });
    if (response.status === 401) { clearAuthAndRedirect(); return new Promise(function () {}); }
    if (!response.ok) throw new Error('Could not load image.');
    const blob = await response.blob();
    const objectUrl = URL.createObjectURL(blob);
    state.imageObjectUrls[url] = objectUrl;
    return objectUrl;
  }

  async function hydrateAuthImages(root) {
    const scope = root || document;
    const images = Array.from(scope.querySelectorAll('img[data-auth-src]')).filter(function (img) {
      return img.getAttribute('data-loaded') !== '1';
    });
    const results = await Promise.all(images.map(async function (img) {
      const url = img.getAttribute('data-auth-src');
      if (!url) {
        img.alt = 'Image could not be loaded';
        img.classList.add('broken-image');
        return { url: url, ok: false, error: 'Missing image URL.' };
      }
      img.setAttribute('data-loaded', '1');
      try {
        const objectUrl = await fetchImageObjectUrl(url);
        img.src = objectUrl;
        return { url: url, ok: true };
      } catch (error) {
        img.alt = 'Image could not be loaded';
        img.classList.add('broken-image');
        return { url: url, ok: false, error: (error && error.message) || 'Image failed to load.' };
      }
    }));
    return results;
  }

  let dragDepth = 0;

  // Cached DOM nodes
  const el = {};

  // ------------------------------------------------------------------ helpers

  function $(selector) {
    return document.querySelector(selector);
  }

  function esc(value) {
    return String(value === null || value === undefined ? '' : value).replace(/[&<>"']/g, function (ch) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch];
    });
  }

  function uid(prefix) {
    return (prefix || 'm') + Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  }

  function plural(count, singular, pluralForm) {
    return count === 1 ? singular : (pluralForm || singular + 's');
  }

  function spineFor(id) {
    let hash = 0;
    for (let i = 0; i < String(id).length; i += 1) {
      hash = (hash * 31 + String(id).charCodeAt(i)) % 9973;
    }
    return SPINES[hash % SPINES.length];
  }

  function formatBytes(bytes) {
    const value = Number(bytes) || 0;
    if (value < 1024 * 1024) return Math.max(1, Math.round(value / 1024)) + ' KB';
    return (value / (1024 * 1024)).toFixed(1) + ' MB';
  }

  function escapeRegex(text) {
    return String(text).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }

  function extractCited(answer, maxSource) {
    const cited = new Set();
    const re = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
    let match;
    while ((match = re.exec(answer || '')) !== null) {
      match[1].split(/\s*,\s*/).forEach(function (piece) {
        if (/^\d+$/.test(piece)) {
          const n = Number(piece);
          if (n >= 1 && n <= maxSource) cited.add(n);
        }
      });
    }
    return Array.from(cited).sort(function (a, b) { return a - b; });
  }

  async function api(path, options) {
    const opts = Object.assign({}, options || {});
    opts.headers = authHeaders(opts.headers);
    const response = await fetch(path, opts);
    if (response.status === 401) {
      clearAuthAndRedirect();
      // Keep the returned promise pending so callers do not log an unhandled rejection while the page redirects.
      return new Promise(function () {});
    }
    let data = null;
    try {
      data = await response.json();
    } catch (error) {
      data = null;
    }
    if (!response.ok) {
      let detail = 'The request failed (' + response.status + ').';
      if (data && data.detail) {
        detail = typeof data.detail === 'string' ? data.detail : 'The request could not be completed.';
      }
      const error = new Error(detail);
      error.status = response.status;
      error.data = data;
      throw error;
    }
    return data;
  }

  function showToast(message, type) {
    const toast = document.createElement('div');
    toast.className = 'toast ' + (type || 'info');
    const icon = type === 'error' ? 'i-close' : type === 'success' ? 'i-check' : 'i-info';
    toast.innerHTML = '<svg aria-hidden="true"><use href="#' + icon + '"/></svg><span>' + esc(message) + '</span>';
    el.toastStack.appendChild(toast);
    const lifetime = type === 'error' ? 6500 : 3800;
    window.setTimeout(function () {
      toast.classList.add('leaving');
      window.setTimeout(function () { toast.remove(); }, 260);
    }, lifetime);
  }

  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return;
    }
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', 'readonly');
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand('copy');
    area.remove();
    if (!ok) throw new Error('Copy failed');
  }

  // ------------------------------------------------------------------ markdown

  function renderInline(raw, sourceCount) {
    let text = esc(raw);
    const codeSpans = [];
    text = text.replace(/`([^`\n]+)`/g, function (_, code) {
      codeSpans.push(code);
      return '\u0000C' + (codeSpans.length - 1) + '\u0000';
    });
    const cites = [];
    text = text.replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, function (match, inner) {
      const numbers = inner.split(/\s*,\s*/).map(Number).filter(function (n) {
        return n >= 1 && n <= sourceCount;
      });
      if (!numbers.length) return match;
      return numbers.map(function (n) {
        cites.push(n);
        return '\u0000K' + (cites.length - 1) + '\u0000';
      }).join('');
    });
    text = text.replace(/\*\*([^*]+?)\*\*/g, '<strong>$1</strong>');
    text = text.replace(/(^|[\s(])\*([^*\n]+?)\*(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
    text = text.replace(/(^|[\s(])_([^_\n]+?)_(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
    text = text.replace(/\u0000C(\d+)\u0000/g, function (_, index) {
      return '<code>' + codeSpans[Number(index)] + '</code>';
    });
    text = text.replace(/\u0000K(\d+)\u0000/g, function (_, index) {
      const n = cites[Number(index)];
      return '<button type="button" class="cite-chip" data-cite="' + n + '" aria-label="Show source ' + n + '" title="Open source ' + n + '">' + n + '</button>';
    });
    return text;
  }

  function renderMarkdown(source, sourceCount) {
    const text = String(source || '').replace(/\r\n/g, '\n');
    if (!text.trim()) return '';
    const lines = text.split('\n');
    let html = '';
    let para = [];
    let list = null;

    function flushPara() {
      if (!para.length) return;
      html += '<p>' + para.map(function (line) { return renderInline(line, sourceCount); }).join('<br>') + '</p>';
      para = [];
    }

    function closeList() {
      if (list) {
        html += '</' + list + '>';
        list = null;
      }
    }

    lines.forEach(function (line) {
      const trimmed = line.trim();
      if (!trimmed) {
        flushPara();
        closeList();
        return;
      }
      if (/^([-*_])\1{2,}$/.test(trimmed)) {
        flushPara();
        closeList();
        return;
      }
      const heading = trimmed.match(/^#{1,4}\s+(.*)$/);
      if (heading) {
        flushPara();
        closeList();
        html += '<h3>' + renderInline(heading[1], sourceCount) + '</h3>';
        return;
      }
      const unordered = line.match(/^\s*[-*•]\s+(.*)$/);
      if (unordered) {
        flushPara();
        if (list !== 'ul') {
          closeList();
          html += '<ul>';
          list = 'ul';
        }
        html += '<li>' + renderInline(unordered[1], sourceCount) + '</li>';
        return;
      }
      const ordered = line.match(/^\s*\d+[.)]\s+(.*)$/);
      if (ordered) {
        flushPara();
        if (list !== 'ol') {
          closeList();
          html += '<ol>';
          list = 'ol';
        }
        html += '<li>' + renderInline(ordered[1], sourceCount) + '</li>';
        return;
      }
      if (list) closeList();
      para.push(trimmed);
    });
    flushPara();
    closeList();
    return html;
  }

  // ------------------------------------------------------------------ messages

  function modeLabel(msg) {
    if (msg.mode === 'llm') return MODE_NAMES[msg.effectiveMode || msg.requestedMode || 'balanced'] + ' answer';
    if (msg.mode === 'extractive') return 'Extractive preview';
    if (msg.mode === 'extractive-fallback') return 'Extractive fallback';
    if (msg.mode === 'none') return 'No documents';
    return 'Searching…';
  }

  function footerHtml(msg) {
    const confidence = msg.confidence || { level: 'none', label: 'No grounding check' };
    const level = ['high', 'medium', 'low', 'none'].indexOf(confidence.level) !== -1 ? confidence.level : 'none';
    const sourceCount = (msg.sources || []).length;
    const citedCount = Array.isArray(msg.cited) ? msg.cited.length : 0;
    const countLabel = sourceCount > 0
      ? '<span class="foot-count">' + Math.min(citedCount, sourceCount) + ' of ' + sourceCount + ' ' + plural(sourceCount, 'passage') + ' cited</span>'
      : '';
    return (
      '<div class="answer-foot">' +
        '<span class="foot-pill" data-level="' + level + '"><span class="foot-dot"></span>' + esc(confidence.label || '') + '</span>' +
        countLabel +
        '<button type="button" class="icon-text-btn" data-copy="' + msg.id + '"><svg aria-hidden="true"><use href="#i-copy"/></svg>Copy</button>' +
        '<button type="button" class="icon-text-btn" data-listen="' + msg.id + '"><svg aria-hidden="true"><use href="#i-spark"/></svg>Listen</button>' +
        '<button type="button" class="icon-text-btn" data-regenerate="' + msg.id + '"><svg aria-hidden="true"><use href="#i-arrow"/></svg>Regenerate</button>' +
      '</div>'
    );
  }

  function messageInner(msg, streaming) {
    if (msg.role === 'user') {
      const chips = Array.isArray(msg.attachments) && msg.attachments.length
        ? '<div class="user-attachments">' + msg.attachments.map(function (id) {
            const doc = state.docs.find(function (item) { return item.id === id; });
            return '<span class="attachment-chip small">' + esc(doc ? doc.filename : id) + '</span>';
          }).join('') + '</div>'
        : '';
      return '<div class="user-bubble">' + esc(msg.content) + chips + '</div>';
    }
    const sourceCount = (msg.sources || []).length;
    let noticeHtml = '';
    if (msg.notice) {
      noticeHtml = '<div class="message-note"><svg aria-hidden="true"><use href="#i-info"/></svg><span>' + esc(msg.notice) + '</span></div>';
    }
    let answerHtml;
    if (streaming && !msg.content) {
      answerHtml = '<div class="thinking" aria-label="Searching your documents"><span></span><span></span><span></span></div>';
    } else {
      answerHtml = renderMarkdown(msg.content, sourceCount);
    }
    let extraHtml = '';
    if (!streaming) {
      if (msg.warning) {
        extraHtml += '<div class="message-note"><svg aria-hidden="true"><use href="#i-info"/></svg><span>' + esc(msg.warning) + '</span></div>';
      }
      if (msg.error) {
        extraHtml += '<div class="message-note error"><svg aria-hidden="true"><use href="#i-info"/></svg><span>' + esc(msg.error) + '</span></div>';
      }
      if (msg.stopped) {
        const text = msg.content
          ? 'Generation stopped. The partial answer is kept above.'
          : 'Generation stopped before an answer arrived.';
        extraHtml += '<div class="message-note info"><svg aria-hidden="true"><use href="#i-info"/></svg><span>' + text + '</span></div>';
      }
    }
    const footHtml = !streaming && (msg.content || msg.error || msg.stopped) ? footerHtml(msg) : '';
    return (
      '<div class="assistant-head">' +
        '<span class="assistant-mark" aria-hidden="true">A</span>' +
        '<span class="assistant-name">Asuna</span>' +
        '<span class="assistant-mode">' + esc(modeLabel(msg)) + '</span>' +
      '</div>' +
      '<div class="assistant-body">' +
        noticeHtml +
        '<div class="answer">' + answerHtml + '</div>' +
        footHtml +
        extraHtml +
      '</div>'
    );
  }

  function paintMessage(msg, streaming) {
    const node = el.messages.querySelector('[data-msg="' + msg.id + '"]');
    if (!node) return;
    node.innerHTML = messageInner(msg, streaming);
    if (streaming && msg.content) {
      const answer = node.querySelector('.answer');
      if (answer) {
        const blocks = answer.querySelectorAll('p, li, h3');
        const cursor = document.createElement('span');
        cursor.className = 'stream-cursor';
        cursor.setAttribute('aria-hidden', 'true');
        (blocks[blocks.length - 1] || answer).appendChild(cursor);
      }
    }
  }

  function appendMessage(msg, streaming) {
    const article = document.createElement('article');
    article.className = 'message ' + msg.role;
    article.dataset.msg = msg.id;
    article.innerHTML = messageInner(msg, !!streaming);
    el.messages.appendChild(article);
    hydrateAuthImages(article);
    return article;
  }

  function paintAllMessages() {
    el.messages.innerHTML = state.messages.map(function (msg) {
      return '<article class="message ' + msg.role + '" data-msg="' + msg.id + '">' + messageInner(msg, false) + '</article>';
    }).join('');
    hydrateAuthImages(el.messages);
  }

  function scrollToBottom(force) {
    const scroller = el.chatScroll;
    const distance = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
    if (force || distance < 170) {
      scroller.scrollTop = scroller.scrollHeight;
    }
  }

  // ------------------------------------------------------------------ evidence

  function highlightTerms(msg) {
    const text = msg.retrievalQuery || msg.question || '';
    const words = (String(text).toLowerCase().match(/[a-z0-9]+(?:['’,][a-z0-9]+)*/g) || []).filter(function (word) {
      return word.length >= 3 && !HIGHLIGHT_STOP.has(word);
    });
    const unique = Array.from(new Set(words)).sort(function (a, b) { return b.length - a.length; });
    return unique.slice(0, 6);
  }

  function highlightExcerpt(text, terms) {
    const html = esc(text);
    if (!terms.length) return html;
    try {
      const re = new RegExp('\\b(' + terms.map(escapeRegex).join('|') + ')\\b', 'gi');
      return html.replace(re, '<mark>$1</mark>');
    } catch (error) {
      return html;
    }
  }

  function sourceCardHtml(source, terms, active) {
    const match = ['hybrid', 'semantic', 'keyword'].indexOf(source.match) !== -1 ? source.match : 'semantic';
    const matchLabel = match === 'hybrid' ? 'Hybrid match' : match === 'semantic' ? 'Semantic match' : 'Keyword match';
    const relevanceText = match === 'keyword'
      ? (source.relevance_pct || 0) + '% relevance'
      : (source.relevance_pct || 0) + '% similarity';
    const text = String(source.text || '');
    const long = text.length > 360;
    const rankPct = Math.round(Math.max(0, Math.min(1, Number(source.match_score) || 0)) * 100);
    const imageUrls = (Array.isArray(source.image_urls) && source.image_urls.length)
      ? source.image_urls
      : (source.image_url ? [source.image_url] : []);
    const imagesHtml = imageUrls.length
      ? '<div class="source-images">' + imageUrls.map(function (url) {
          return '<div class="source-image"><img src="" alt="" loading="lazy" data-auth-src="' + esc(url) + '" data-lightbox="' + esc(url) + '" /></div>';
        }).join('') + '</div>'
      : '';
    return (
      '<article class="evidence-card' + (active ? ' active' : '') + '" data-source="' + source.n + '" tabindex="0" aria-label="Source ' + source.n + ': ' + esc(source.filename) + ', page ' + source.page + '">' +
        '<div class="source-head">' +
          '<span class="source-num">' + source.n + '</span>' +
          '<div class="source-info">' +
            '<div class="source-file" title="' + esc(source.filename) + '">' + esc(source.filename) + '</div>' +
            '<div class="source-meta">' +
              '<span>Page ' + esc(source.page) + '</span>' +
              '<span class="tag ' + match + '">' + matchLabel + '</span>' +
              '<span>' + relevanceText + '</span>' +
            '</div>' +
          '</div>' +
        '</div>' +
        imagesHtml +
        '<p class="source-excerpt' + (long ? ' clamped' : '') + '">' + highlightExcerpt(text, terms) + '</p>' +
        '<div class="source-foot">' +
          '<div class="source-meter" title="Combined rank strength from semantic and keyword search">' +
            '<span>Rank strength</span>' +
            '<span class="bar"><i style="width:' + rankPct + '%"></i></span>' +
            '<span>' + rankPct + '%</span>' +
          '</div>' +
          (long ? '<button type="button" class="expand-btn">Show full passage</button>' : '') +
        '</div>' +
      '</article>'
    );
  }

  const HOW_LIST_HTML =
    '<div class="evidence-empty">' +
      '<div class="evidence-empty-icon"><svg aria-hidden="true"><use href="#i-quote"/></svg></div>' +
      '<h3>Your receipts will appear here</h3>' +
      '<p>Ask a question and the exact passages behind the answer show up in this rail, numbered to match the citations.</p>' +
      '<ul class="how-list">' +
        '<li><svg aria-hidden="true"><use href="#i-search"/></svg><div><strong>Two kinds of search</strong><span>Meaning (embeddings) and exact words (BM25) run together, then fuse.</span></div></li>' +
        '<li><svg aria-hidden="true"><use href="#i-shield"/></svg><div><strong>Answers tied to text</strong><span>Every claim carries a [n] citation that points to one of these cards.</span></div></li>' +
        '<li><svg aria-hidden="true"><use href="#i-book"/></svg><div><strong>Honest gaps</strong><span>When the passages do not cover a topic, Asuna says so instead of guessing.</span></div></li>' +
      '</ul>' +
    '</div>';

  function syncChipHighlight() {
    el.messages.querySelectorAll('.cite-chip.active').forEach(function (chip) { chip.classList.remove('active'); });
    if (!state.activeCite || !state.activeEvidenceId) return;
    const node = el.messages.querySelector('[data-msg="' + state.activeEvidenceId + '"]');
    if (!node) return;
    node.querySelectorAll('.cite-chip[data-cite="' + state.activeCite + '"]').forEach(function (chip) {
      chip.classList.add('active');
    });
  }

  function renderEvidence() {
    const msg = state.messages.find(function (item) { return item.id === state.activeEvidenceId; }) || null;
    const sources = (msg && Array.isArray(msg.sources)) ? msg.sources : [];
    const hasCheck = !!(msg && msg.confidence);

    el.evidenceCount.hidden = sources.length === 0;
    el.evidenceCount.textContent = String(sources.length);

    if (!hasCheck) {
      el.evidenceTitle.textContent = 'Sources for this answer';
      el.confidenceCard.dataset.level = 'none';
      el.confidenceCard.innerHTML =
        '<div class="confidence-top"><span class="confidence-label">Grounding check</span><span class="meter" aria-hidden="true"><i></i><i></i><i></i></span></div>' +
        '<h3 class="confidence-title">Waiting for a question</h3>' +
        '<p class="confidence-note">Ask something and this panel will show how closely your sources match, plus the exact passages behind the answer.</p>';
      el.statsRow.hidden = true;
      el.statsRow.innerHTML = '';
      el.evidenceList.innerHTML = HOW_LIST_HTML;
      syncChipHighlight();
      return;
    }

    const confidence = msg.confidence;
    const level = ['high', 'medium', 'low', 'none'].indexOf(confidence.level) !== -1 ? confidence.level : 'none';
    const scoreValue = confidence.score !== undefined && confidence.score !== null ? confidence.score : confidence.top_relevance;
    const topPct = Math.round(Math.max(0, Math.min(1, Number(scoreValue) || 0)) * 100);
    el.evidenceTitle.textContent = sources.length ? 'Sources for this answer' : 'No matching sources';
    el.confidenceCard.dataset.level = level;
    el.confidenceCard.innerHTML =
      '<div class="confidence-top"><span class="confidence-label">Grounding check</span><span class="meter" aria-hidden="true"><i></i><i></i><i></i></span></div>' +
      '<h3 class="confidence-title">' + esc(confidence.label || 'No passages found') + '</h3>' +
      '<p class="confidence-note">' + esc(confidence.note || '') + '</p>' +
      (level !== 'none'
        ? '<div class="confidence-score"><span>Grounding score</span><div class="score-track"><span style="width:' + topPct + '%"></span></div><span>' + topPct + '%</span></div>'
        : '');

    const stats = msg.stats || null;
    if (stats && typeof stats.passages_selected !== 'undefined') {
      el.statsRow.hidden = false;
      el.statsRow.innerHTML =
        '<div class="stat"><span class="stat-value">' + esc(stats.passages_selected) + '</span><span class="stat-label">passages shown</span></div>' +
        '<div class="stat"><span class="stat-value">' + esc(stats.chunks_searched) + '</span><span class="stat-label">passages searched</span></div>' +
        '<div class="stat"><span class="stat-value">' + esc(stats.docs_searched) + '</span><span class="stat-label">' + plural(Number(stats.docs_searched) || 0, 'document') + '</span></div>' +
        (msg.retrievalQuery ? '<div class="query-echo">Search query used for retrieval: <em>' + esc(msg.retrievalQuery) + '</em></div>' : '');
    } else {
      el.statsRow.hidden = true;
      el.statsRow.innerHTML = '';
    }

    if (!sources.length) {
      el.evidenceList.innerHTML =
        '<div class="evidence-empty compact">' +
          '<h3>No matching passages</h3>' +
          '<p>Nothing in your library was close enough to this question. Try other words, ask about a specific term, or add a PDF that covers the topic.</p>' +
        '</div>';
      syncChipHighlight();
      return;
    }

    const terms = highlightTerms(msg);
    el.evidenceList.innerHTML = sources.map(function (source) {
      return sourceCardHtml(source, terms, source.n === state.activeCite);
    }).join('');
    syncChipHighlight();
    hydrateAuthImages(el.evidenceList);
  }

  function focusSource(msgId, n) {
    const msg = state.messages.find(function (item) { return item.id === msgId; });
    if (!msg || !n) return;
    if (n < 1 || n > (msg.sources || []).length) return;
    state.activeEvidenceId = msgId;
    state.activeCite = n;
    renderEvidence();
    syncChipHighlight();
    if (window.innerWidth <= 1180) openDrawer(el.evidence);
    window.requestAnimationFrame(function () {
      const card = el.evidenceList.querySelector('.evidence-card[data-source="' + n + '"]');
      if (card) card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
  }

  function selectSourceCard(n) {
    const msg = state.messages.find(function (item) { return item.id === state.activeEvidenceId; });
    if (!msg) return;
    state.activeCite = n;
    el.evidenceList.querySelectorAll('.evidence-card').forEach(function (card) {
      card.classList.toggle('active', Number(card.dataset.source) === n);
    });
    syncChipHighlight();
  }

  // ------------------------------------------------------------------ library

  function renderStatus() {
    if (!state.status) return;
    const llm = state.status.llm || {};
    if (llm.configured) {
      el.modelBadge.dataset.state = 'on';
      el.modelLabel.textContent = 'Answer model · ' + (llm.provider || 'Connected');
      el.modelName.textContent = llm.model || 'Connected';
      el.modelName.title = llm.model || '';
      el.composerNote.textContent = 'Answers cite your PDFs like [1] and [2]. Click a citation to open the exact passage.';
    } else {
      el.modelBadge.dataset.state = 'preview';
      el.modelLabel.textContent = 'Extractive preview';
      el.modelName.textContent = 'No answer model configured';
      el.modelName.title = '';
      el.composerNote.textContent = 'Extractive preview: answers quote the closest sentences from your PDFs. Add an LLM API key and restart for written answers.';
    }
  }

  function renderLibrary() {
    const docs = state.docs;
    const chunks = docs.reduce(function (sum, doc) { return sum + (Number(doc.chunks) || 0); }, 0);
    state.totalChunks = chunks;
    el.docCount.textContent = docs.length + ' ' + plural(docs.length, 'doc');
    el.chunkSummary.textContent = chunks + ' ' + plural(chunks, 'passage');
    if (!docs.length) {
      el.docList.innerHTML = '<p class="doc-empty">No PDFs yet. Add one above to open the reading room.</p>';
      return;
    }
    el.docList.innerHTML = docs.map(function (doc) {
      const pages = Number(doc.pages) || 0;
      const docChunks = Number(doc.chunks) || 0;
      const thumb = doc.image_url
        ? '<img class="doc-thumb" src="" alt="" loading="lazy" data-auth-src="' + esc(doc.image_url) + '" data-lightbox="' + esc(doc.image_url) + '" />'
        : '<span class="doc-spine" style="background:' + spineFor(doc.id) + '" aria-hidden="true"></span>';
      const attached = state.attachments.indexOf(doc.id) !== -1;
      return (
        '<div class="doc-item' + (attached ? ' attached' : '') + '" data-id="' + esc(doc.id) + '">' +
          thumb +
          '<div class="doc-main">' +
            '<div class="doc-name" title="' + esc(doc.filename) + '">' + esc(doc.filename) + '</div>' +
            '<div class="doc-meta">' + (doc.kind === 'image' ? 'Image' : pages + ' ' + plural(pages, 'page')) + ' · ' + docChunks + ' ' + plural(docChunks, 'passage') + ' · ' + formatBytes(doc.size_bytes) + '</div>' +
          '</div>' +
          '<button type="button" class="doc-attach" data-attach="' + esc(doc.id) + '" aria-label="Attach ' + esc(doc.filename) + ' to the question" title="Attach to question">' +
            '<svg aria-hidden="true"><use href="#i-plus"/></svg>' +
          '</button>' +
          '<button type="button" class="doc-del" data-delete="' + esc(doc.id) + '" aria-label="Remove ' + esc(doc.filename) + '" title="Remove document">' +
            '<svg aria-hidden="true"><use href="#i-trash"/></svg>' +
          '</button>' +
        '</div>'
      );
    }).join('');
  }

  function titleFromFilename(filename) {
    const title = String(filename || '').replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim();
    return title ? title.charAt(0).toUpperCase() + title.slice(1) : '';
  }

  function renderDeskTitle() {
    let title = 'Empty desk';
    if (state.docs.length === 1) title = titleFromFilename(state.docs[0].filename) || state.docs[0].filename;
    else if (state.docs.length > 1) title = state.docs.length + ' documents, one thread';
    el.deskTitle.textContent = title;
    el.deskTitle.title = title;
    document.title = 'Asuna — ' + (title === 'Empty desk' ? 'Ask your PDFs. See the evidence.' : title);
  }

  function renderEmpty() {
    if (!state.ready) return;
    if (state.messages.length > 0) {
      el.emptyState.hidden = true;
      el.emptyState.innerHTML = '';
      return;
    }
    el.emptyState.hidden = false;
    const docs = state.docs;
    if (!docs.length) {
      el.emptyState.innerHTML =
        '<span class="hero-kicker"><svg aria-hidden="true"><use href="#i-spark"/></svg>A reading desk for your PDFs</span>' +
        '<h1 class="hero-title">Read closely.<br><em>Ask freely.</em></h1>' +
        '<p class="hero-lead">Asuna reads your PDFs, finds the exact passages that matter, and writes answers you can trace back to the page.</p>' +
        '<div class="hero-rule">Start here</div>' +
        '<div class="onboarding-card">' +
          '<div class="onboarding-icon" aria-hidden="true"><svg><use href="#i-upload"/></svg></div>' +
          '<div class="onboarding-copy">' +
            '<strong>Open your first PDF</strong>' +
            '<p>Drop a paper, report, or contract. It is read, chunked, and indexed on this machine in seconds.</p>' +
            '<div class="onboarding-actions">' +
              '<button type="button" class="btn btn-accent" data-action="add-files"><svg aria-hidden="true"><use href="#i-plus"/></svg>Choose PDFs</button>' +
              '<button type="button" class="btn btn-ghost" data-action="add-sample"><svg aria-hidden="true"><use href="#i-book"/></svg>Try the sample guide</button>' +
            '</div>' +
          '</div>' +
        '</div>' +
        '<div class="hero-steps">' +
          '<div class="hero-step"><span>01</span><strong>Add PDFs</strong><p>Up to 25 MB each. Text is extracted and split into passages.</p></div>' +
          '<div class="hero-step"><span>02</span><strong>Ask naturally</strong><p>Semantic and keyword search work together to find the right pages.</p></div>' +
          '<div class="hero-step"><span>03</span><strong>Check the evidence</strong><p>Every claim carries a citation. Click it to read the source passage.</p></div>' +
        '</div>';
      return;
    }

    const chunks = state.totalChunks || docs.reduce(function (sum, doc) { return sum + (Number(doc.chunks) || 0); }, 0);
    let suggestions = (state.suggestions || []).filter(Boolean).slice(0, 4);
    if (!suggestions.length) {
      suggestions = ['Summarize the key points in my documents.', 'What are the main findings?'];
    }
    el.emptyState.innerHTML =
      '<span class="hero-kicker"><svg aria-hidden="true"><use href="#i-spark"/></svg>' +
        docs.length + ' ' + plural(docs.length, 'document') + ' · ' + chunks + ' ' + plural(chunks, 'passage') + ' indexed' +
      '</span>' +
      '<h1 class="hero-title">Your desk is ready.<br><em>What are you looking for?</em></h1>' +
      '<p class="hero-lead">Ask a question in your own words. Asuna finds the passages that matter and shows you exactly where each answer comes from.</p>' +
      '<div class="hero-rule">Suggested starting points</div>' +
      '<div class="suggestion-grid">' +
        suggestions.map(function (prompt) {
          return '<button type="button" class="suggestion-btn" data-suggestion="' + esc(prompt) + '"><span>' + esc(prompt) + '</span><svg aria-hidden="true"><use href="#i-arrow"/></svg></button>';
        }).join('') +
      '</div>';
  }

  async function refreshStatus() {
    try {
      state.status = await api('/api/status');
      renderStatus();
    } catch (error) {
      el.modelBadge.dataset.state = 'preview';
      el.modelLabel.textContent = 'Server offline';
      el.modelName.textContent = 'Could not reach the backend';
    }
  }

  async function refreshLibrary() {
    const data = await api('/api/documents');
    state.docs = Array.isArray(data.documents) ? data.documents : [];
    state.totalChunks = Number(data.total_chunks) || 0;
    renderLibrary();
    renderDeskTitle();
    renderEmpty();
    await hydrateAuthImages(el.docList);
  }

  async function refreshSuggestions() {
    try {
      const data = await api('/api/suggestions');
      state.suggestions = Array.isArray(data.suggestions) ? data.suggestions : [];
    } catch (error) {
      state.suggestions = [];
    }
    renderEmpty();
  }

  // ------------------------------------------------------------------ drawers

  function openDrawer(drawer) {
    const other = drawer === el.library ? el.evidence : el.library;
    other.classList.remove('open');
    drawer.classList.add('open');
    el.scrim.hidden = false;
  }

  function closeDrawers() {
    el.library.classList.remove('open');
    el.evidence.classList.remove('open');
    el.scrim.hidden = true;
  }

  function handleResize() {
    if (window.innerWidth > 1180) {
      closeDrawers();
    } else if (window.innerWidth > 880 && el.library.classList.contains('open')) {
      el.library.classList.remove('open');
      if (!el.evidence.classList.contains('open')) el.scrim.hidden = true;
    }
  }

  // ------------------------------------------------------------------ uploads

  function pickFiles() {
    if (state.uploading) return;
    el.fileInput.value = '';
    el.fileInput.click();
  }

  async function uploadFiles(fileList) {
    if (state.uploading) {
      showToast('Hold on — still reading the last PDFs.', 'info');
      return;
    }
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const accepted = [];
    files.forEach(function (file) {
      const name = file.name || 'Untitled.pdf';
      const isPdf = /\.pdf$/i.test(name) || file.type === 'application/pdf';
      const isImage = /\.(png|jpe?g|webp|gif|bmp|tiff?)$/i.test(name) || /^image\//.test(file.type || '');
      if (!isPdf && !isImage) {
        showToast(name + ': only PDF and image files are supported.', 'error');
        return;
      }
      if (file.size > MAX_FILE_MB * 1024 * 1024) {
        showToast(name + ': this file is larger than ' + MAX_FILE_MB + ' MB.', 'error');
        return;
      }
      accepted.push(file);
    });
    if (!accepted.length) return;
    let batch = accepted;
    if (accepted.length > MAX_FILES) {
      batch = accepted.slice(0, MAX_FILES);
      showToast('Up to ' + MAX_FILES + ' PDFs are read at a time. The first ' + MAX_FILES + ' were sent.', 'error');
    }

    state.uploading = true;
    el.addFilesBtn.disabled = true;
    el.dropzone.classList.add('busy');
    el.uploadText.textContent = 'Reading ' + batch.length + ' PDF' + (batch.length === 1 ? '' : 's') + ' — extracting, chunking, embedding…';
    el.uploadProgress.hidden = false;

    try {
      const form = new FormData();
      batch.forEach(function (file) { form.append('files', file, file.name || 'Untitled.pdf'); });
              const response = await fetch('/api/documents', { method: 'POST', headers: state.token ? { 'Authorization': 'Bearer ' + state.token } : {}, body: form });
      if (response.status === 401) { clearAuthAndRedirect(); return new Promise(function () {}); }
      let data = null;
      try { data = await response.json(); } catch (error) { data = null; }
      if (!data) throw new Error('The server answered with status ' + response.status + '.');
      if (typeof data.detail === 'string') throw new Error(data.detail);

      const added = Array.isArray(data.documents) ? data.documents : [];
      const failed = Array.isArray(data.errors) ? data.errors : [];

      if (added.length === 1) {
        const doc = added[0];
        showToast('Added "' + doc.filename + '" — ' + doc.pages + ' ' + plural(doc.pages, 'page') + ', ' + doc.chunks + ' ' + plural(doc.chunks, 'passage') + '.', 'success');
      } else if (added.length > 1) {
        const pages = added.reduce(function (sum, doc) { return sum + (Number(doc.pages) || 0); }, 0);
        const chunks = added.reduce(function (sum, doc) { return sum + (Number(doc.chunks) || 0); }, 0);
        showToast('Added ' + added.length + ' PDFs — ' + pages + ' pages, ' + chunks + ' passages.', 'success');
      }
      failed.slice(0, 2).forEach(function (item) {
        showToast(item.filename + ': ' + item.error, 'error');
      });
      if (failed.length > 2) {
        showToast((failed.length - 2) + ' more PDF' + (failed.length - 2 === 1 ? '' : 's') + ' could not be read.', 'error');
      }
      if (!response.ok && !added.length && !failed.length) {
        throw new Error('The upload failed with status ' + response.status + '.');
      }

      await Promise.all([refreshLibrary(), refreshStatus(), refreshSuggestions()]);
      renderEmpty();
      if (state.attachMode && added.length) {
        added.forEach(function (doc) {
          if (state.attachments.indexOf(doc.id) === -1) state.attachments.push(doc.id);
        });
        renderAttachments();
      }
      state.attachMode = false;
      if (added.length && state.messages.length === 0 && window.innerWidth > 880) el.questionInput.focus();
    } catch (error) {
      console.error(error);
      showToast(error && error.message ? error.message : 'Could not upload those PDFs. Try again.', 'error');
    } finally {
      state.uploading = false;
      el.addFilesBtn.disabled = false;
      el.dropzone.classList.remove('busy');
      el.uploadProgress.hidden = true;
    }
  }

  async function loadSample() {
    if (state.uploading) return;
    state.uploading = true;
    el.addFilesBtn.disabled = true;
    el.dropzone.classList.add('busy');
    el.uploadText.textContent = 'Adding the sample guide — extracting, chunking, embedding…';
    el.uploadProgress.hidden = false;
    try {
      const data = await api('/api/sample', { method: 'POST' });
      const doc = data && Array.isArray(data.documents) ? data.documents[0] : null;
      if (doc) {
        showToast('Added "' + doc.filename + '" — ' + doc.pages + ' ' + plural(doc.pages, 'page') + ', ' + doc.chunks + ' ' + plural(doc.chunks, 'passage') + '.', 'success');
      }
      await Promise.all([refreshLibrary(), refreshStatus(), refreshSuggestions()]);
      renderEmpty();
      if (window.innerWidth > 880) el.questionInput.focus();
    } catch (error) {
      console.error(error);
      showToast(error && error.message ? error.message : 'Could not add the sample guide. Try again.', 'error');
    } finally {
      state.uploading = false;
      el.addFilesBtn.disabled = false;
      el.dropzone.classList.remove('busy');
      el.uploadProgress.hidden = true;
    }
  }

  function hasDraggedFiles(event) {
    const types = event.dataTransfer && event.dataTransfer.types;
    if (!types) return false;
    return Array.from(types).indexOf('Files') !== -1;
  }

  // ------------------------------------------------------------------ delete

  function openDeleteModal(id) {
    const doc = state.docs.find(function (item) { return item.id === id; });
    if (!doc) return;
    pendingDeleteId = id;
    el.modalTitle.textContent = 'Remove this document?';
    el.modalText.innerHTML = '<strong>' + esc(doc.filename) + '</strong> and its ' + doc.chunks + ' ' + plural(doc.chunks, 'passage') + ' will leave your library. Past answers that quoted it stay in this thread.';
    el.modal.hidden = false;
    window.setTimeout(function () { el.modalConfirm.focus(); }, 30);
  }

  function closeModal() {
    el.modal.hidden = true;
    pendingDeleteId = null;
  }

  async function confirmDelete() {
    const id = pendingDeleteId;
    if (!id || el.modalConfirm.disabled) return;
    const doc = state.docs.find(function (item) { return item.id === id; });
    const label = doc ? doc.filename : 'document';
    el.modalConfirm.disabled = true;
    el.modalConfirm.textContent = 'Removing…';
    try {
      await api('/api/documents/' + encodeURIComponent(id), { method: 'DELETE' });
      showToast('Removed "' + label + '" from your library.', 'success');
      closeModal();
      await Promise.all([refreshLibrary(), refreshStatus(), refreshSuggestions()]);
      renderEmpty();
      if (!state.docs.length && !state.messages.length) {
        state.activeEvidenceId = null;
        state.activeCite = null;
        renderEvidence();
      }
    } catch (error) {
      showToast(error && error.message ? error.message : 'Could not remove that document.', 'error');
      closeModal();
    } finally {
      el.modalConfirm.disabled = false;
      el.modalConfirm.textContent = 'Remove document';
    }
  }

  // ------------------------------------------------------------------ chat

  function autoGrow() {
    const input = el.questionInput;
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 168) + 'px';
  }

  function updateSendState() {
    el.sendBtn.disabled = state.streaming || !el.questionInput.value.trim();
  }

  function setStreaming(on) {
    state.streaming = on;
    el.sendBtn.hidden = on;
    el.stopBtn.hidden = !on;
    updateSendState();
  }

  function finalizeStopped(msg) {
    msg.stopped = true;
    msg.cited = extractCited(msg.content, (msg.sources || []).length);
    paintMessage(msg, false);
  }

  function finalizeError(msg, text) {
    msg.error = text || 'Something went wrong while sending the question. Try again.';
    msg.cited = extractCited(msg.content, (msg.sources || []).length);
    paintMessage(msg, false);
    if (state.activeEvidenceId === msg.id) renderEvidence();
    scrollToBottom(false);
  }

  function handleStreamEvent(event, msg) {
    if (!event || typeof event.type !== 'string') return false;

    if (event.type === 'meta') {
      msg.sources = Array.isArray(event.sources) ? event.sources : [];
      msg.confidence = event.confidence || null;
      msg.stats = event.stats || null;
      msg.mode = event.mode || msg.mode;
      msg.retrievalQuery = event.retrieval_query || null;
      state.activeEvidenceId = msg.id;
      state.activeCite = null;
      renderEvidence();
      paintMessage(msg, true);
      return false;
    }

    if (event.type === 'token') {
      msg.content += event.text || '';
      paintMessage(msg, true);
      scrollToBottom(false);
      return false;
    }

    if (event.type === 'notice') {
      msg.notice = event.message || 'The answer model is unavailable. Showing an extractive preview instead.';
      paintMessage(msg, true);
      scrollToBottom(false);
      return false;
    }

    if (event.type === 'done') {
      msg.content = event.answer || msg.content;
      msg.cited = Array.isArray(event.cited) ? event.cited : extractCited(msg.content, (msg.sources || []).length);
      msg.mode = event.mode || msg.mode;
      msg.warning = event.warning || null;
      msg.done = true;
      paintMessage(msg, false);
      if (state.activeEvidenceId === msg.id) renderEvidence();
      if (state.autoRead && msg.content) speakText(msg.content);
      scrollToBottom(false);
      return true;
    }

    if (event.type === 'error') {
      msg.error = event.message || 'The server could not finish this answer.';
      msg.cited = extractCited(msg.content, (msg.sources || []).length);
      msg.done = true;
      paintMessage(msg, false);
      if (state.activeEvidenceId === msg.id) renderEvidence();
      scrollToBottom(false);
      return true;
    }

    return false;
  }

  async function sendQuestion(rawText) {
    const question = String(rawText || '').trim();
    if (!question || state.streaming) return;

    const llmConfigured = !!(state.status && state.status.llm && state.status.llm.configured);
    if (!state.docs.length && !llmConfigured) {
      showToast('Add a PDF first, then ask a question.', 'error');
      if (window.innerWidth <= 880) {
        openDrawer(el.library);
      } else {
        el.dropzone.classList.add('dragover');
        window.setTimeout(function () { el.dropzone.classList.remove('dragover'); }, 900);
      }
      return;
    }

    const history = state.messages
      .filter(function (msg) {
        return msg.role === 'user' ? !!msg.content : (msg.content && !msg.error && msg.mode !== 'none' && msg.mode !== 'extractive' && msg.mode !== 'extractive-fallback');
      })
      .slice(-8)
      .map(function (msg) { return { role: msg.role, content: msg.content }; });

    const attachments = state.attachments.slice();
    const userMsg = { id: uid('u'), role: 'user', content: question, attachments: attachments, ts: Date.now() };
    const assistantMsg = {
      id: uid('a'),
      role: 'assistant',
      content: '',
      mode: null,
      requestedMode: state.mode,
      effectiveMode: state.mode,
      question: question,
      sources: [],
      confidence: null,
      stats: null,
      cited: [],
      notice: null,
      warning: null,
      error: null,
      stopped: false,
      retrievalQuery: null,
      done: false,
      ts: Date.now()
    };

    state.messages.push(userMsg, assistantMsg);
    state.attachments = [];
    renderAttachments();
    el.questionInput.value = '';
    autoGrow();
    updateSendState();
    el.emptyState.hidden = true;
    el.emptyState.innerHTML = '';
    appendMessage(userMsg, false);
    appendMessage(assistantMsg, true);
    scrollToBottom(true);
    setStreaming(true);

    const controller = new AbortController();
    state.controller = controller;
    let streamFinished = false;

    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({ question: question, mode: state.mode, history: history, doc_ids: attachments.length ? attachments : null }),
        signal: controller.signal
      });

      if (response.status === 401) {
        clearAuthAndRedirect();
        return new Promise(function () {});
      }

      if (!response.ok) {
        let detail = 'The server answered with status ' + response.status + '.';
        try {
          const data = await response.json();
          if (data && typeof data.detail === 'string') detail = data.detail;
        } catch (error) { /* keep the default message */ }
        throw new Error(detail);
      }
      if (!response.body) throw new Error('This browser cannot stream answers. Try a current browser.');

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        let boundary;
        while ((boundary = buffer.indexOf('\n\n')) !== -1) {
          const frame = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          frame.split('\n').forEach(function (line) {
            if (line.indexOf('data:') !== 0) return;
            const payloadText = line.slice(5).trim();
            if (!payloadText) return;
            let event;
            try { event = JSON.parse(payloadText); } catch (error) { return; }
            if (handleStreamEvent(event, assistantMsg)) streamFinished = true;
          });
        }
      }

      if (!streamFinished) {
        if (controller.signal.aborted) finalizeStopped(assistantMsg);
        else finalizeError(assistantMsg, 'The connection closed before the answer finished. Send the question again to retry.');
      }
    } catch (error) {
      if (error && error.name === 'AbortError') {
        finalizeStopped(assistantMsg);
      } else {
        console.error(error);
        finalizeError(assistantMsg, (error && error.message) || 'Could not reach the server. Check that it is running and try again.');
      }
    } finally {
      setStreaming(false);
      state.controller = null;
      if (state.activeEvidenceId === assistantMsg.id) renderEvidence();
      persistThread();
      scrollToBottom(false);
      if (window.innerWidth > 880) el.questionInput.focus();
    }
  }

  async function copyAnswer(msgId, button) {
    const msg = state.messages.find(function (item) { return item.id === msgId; });
    if (!msg) return;
    try {
      await copyText(msg.content || '');
      button.innerHTML = '<svg aria-hidden="true"><use href="#i-check"/></svg>Copied';
      showToast('Answer copied to clipboard.', 'success');
      window.setTimeout(function () {
        if (button.isConnected) button.innerHTML = '<svg aria-hidden="true"><use href="#i-copy"/></svg>Copy';
      }, 1700);
    } catch (error) {
      showToast('Copy failed. Select the text and copy it manually.', 'error');
    }
  }

  // ------------------------------------------------------------------ thread

  function cleanMessage(msg) {
    return {
      id: msg.id,
      role: msg.role,
      content: msg.content || '',
      mode: msg.mode || null,
      requestedMode: msg.requestedMode || 'balanced',
      effectiveMode: msg.effectiveMode || msg.requestedMode || 'balanced',
      question: msg.question || '',
      sources: Array.isArray(msg.sources) ? msg.sources : [],
      confidence: msg.confidence || null,
      stats: msg.stats || null,
      cited: Array.isArray(msg.cited) ? msg.cited : [],
      notice: msg.notice || null,
      warning: msg.warning || null,
      error: msg.error || null,
      stopped: !!msg.stopped,
      retrievalQuery: msg.retrievalQuery || null,
      ts: msg.ts || Date.now()
    };
  }

  function cleanThreadMessage(msg) {
    return cleanMessage(msg);
  }

  function threadTitle(messages) {
    const firstUser = (messages || []).find(function (msg) { return msg.role === 'user' && msg.content; });
    if (!firstUser) return 'New chat';
    const text = String(firstUser.content).trim().replace(/\s+/g, ' ');
    return text.length > 42 ? text.slice(0, 39).trim() + '…' : (text || 'New chat');
  }

  function saveCurrentThread() {
    if (!state.ready || !state.currentThreadId) return;
    const thread = state.threads.find(function (item) { return item.id === state.currentThreadId; });
    if (!thread) return;
    thread.title = threadTitle(state.messages);
    thread.mode = state.mode;
    thread.activeEvidenceId = state.activeEvidenceId;
    thread.messages = state.messages.slice(-24).map(cleanThreadMessage);
    thread.updatedAt = Date.now();
    try {
      window.localStorage.setItem(threadsStorageKey(), JSON.stringify({ activeThreadId: state.currentThreadId, threads: state.threads }));
    } catch (error) { /* ignore storage errors */ }
    renderThreads();
  }

  function loadThread(id) {
    if (state.streaming) return;
    saveCurrentThread();
    const thread = state.threads.find(function (item) { return item.id === id; });
    if (!thread) return;
    state.currentThreadId = thread.id;
    state.mode = thread.mode || 'balanced';
    state.messages = (thread.messages || []).map(function (msg) {
      return Object.assign({
        mode: null,
        requestedMode: 'balanced',
        effectiveMode: 'balanced',
        question: '',
        sources: [],
        confidence: null,
        stats: null,
        cited: [],
        notice: null,
        warning: null,
        error: null,
        stopped: false,
        retrievalQuery: null,
        attachments: []
      }, msg);
    });
    state.activeEvidenceId = thread.activeEvidenceId || null;
    if (!state.messages.some(function (msg) { return msg.id === state.activeEvidenceId && msg.confidence; })) {
      const lastWithEvidence = state.messages.slice().reverse().find(function (msg) {
        return msg.role === 'assistant' && msg.confidence;
      });
      state.activeEvidenceId = lastWithEvidence ? lastWithEvidence.id : null;
    }
    el.messages.innerHTML = '';
    state.messages.forEach(function (msg) { appendMessage(msg, false); });
    el.questionInput.value = '';
    autoGrow();
    updateSendState();
    applyModeUI();
    renderEmpty();
    renderEvidence();
    renderThreads();
    saveCurrentThread();
    if (window.innerWidth > 880) el.questionInput.focus();
  }

  function createThread() {
    const thread = { id: uid('t'), title: 'New chat', mode: 'balanced', activeEvidenceId: null, messages: [], updatedAt: Date.now() };
    state.threads.unshift(thread);
    return thread;
  }

  function newThread() {
    if (state.streaming) {
      showToast('Stop the current answer first, then start a new thread.', 'error');
      return;
    }
    saveCurrentThread();
    const thread = createThread();
    state.currentThreadId = thread.id;
    state.mode = 'balanced';
    state.messages = [];
    state.activeEvidenceId = null;
    state.activeCite = null;
    el.messages.innerHTML = '';
    el.questionInput.value = '';
    autoGrow();
    updateSendState();
    applyModeUI();
    renderEmpty();
    renderEvidence();
    renderThreads();
    saveCurrentThread();
    closeDrawers();
    if (window.innerWidth > 880) el.questionInput.focus();
  }

  function deleteThread(id) {
    if (state.streaming) return;
    const index = state.threads.findIndex(function (item) { return item.id === id; });
    if (index === -1) return;
    state.threads.splice(index, 1);
    if (!state.threads.length) createThread();
    if (state.currentThreadId === id) {
      loadThread(state.threads[0].id);
    } else {
      saveCurrentThread();
      renderThreads();
    }
  }

  function renderThreads() {
    if (!el.threadList) return;
    if (el.threadCount) el.threadCount.textContent = state.threads.length + ' ' + plural(state.threads.length, 'chat');
    el.threadList.innerHTML = state.threads.map(function (thread) {
      const active = thread.id === state.currentThreadId;
      const count = (thread.messages || []).filter(function (msg) { return msg.role === 'user'; }).length;
      return (
        '<button type="button" class="thread-item' + (active ? ' active' : '') + '" data-thread="' + esc(thread.id) + '">' +
          '<span class="thread-title">' + esc(thread.title || 'New chat') + '</span>' +
          '<span class="thread-meta">' + count + ' ' + plural(count, 'message') + '</span>' +
          '<span class="thread-delete" data-delete-thread="' + esc(thread.id) + '" role="button" aria-label="Delete chat">&times;</span>' +
        '</button>'
      );
    }).join('');
  }

  function persistThread() {
    saveCurrentThread();
  }

  function restoreThread() {
    try {
      const raw = window.localStorage.getItem(threadsStorageKey());
      if (!raw) return;
      const data = JSON.parse(raw);
      if (data && Array.isArray(data.threads) && data.threads.length) {
        state.threads = data.threads;
      } else if (data && Array.isArray(data.messages)) {
        const thread = { id: uid('t'), title: threadTitle(data.messages), mode: data.mode || 'balanced', activeEvidenceId: data.activeEvidenceId || null, messages: data.messages, updatedAt: Date.now() };
        state.threads = [thread];
      }
      if (!state.threads.length) state.threads = [createThread()];
      state.currentThreadId = (data && data.activeThreadId) || state.threads[0].id;
      if (!state.threads.some(function (item) { return item.id === state.currentThreadId; })) state.currentThreadId = state.threads[0].id;
      loadThread(state.currentThreadId);
    } catch (error) {
      state.threads = [createThread()];
      state.currentThreadId = state.threads[0].id;
      loadThread(state.currentThreadId);
    }
  }

  function applyModeUI() {
    el.modeSwitch.querySelectorAll('button[data-mode]').forEach(function (button) {
      const active = button.dataset.mode === state.mode;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  // ------------------------------------------------------------------ events

  function cacheDom() {
    el.library = $('#library');
    el.closeLibrary = $('#closeLibrary');
    el.openLibrary = $('#openLibrary');
    el.addFilesBtn = $('#addFilesBtn');
    el.dropzone = $('#dropzone');
    el.uploadProgress = $('#uploadProgress');
    el.uploadText = $('#uploadText');
    el.docCount = $('#docCount');
    el.chunkSummary = $('#chunkSummary');
    el.docList = $('#docList');
    el.modelBadge = $('#modelBadge');
    el.modelLabel = $('#modelLabel');
    el.modelName = $('#modelName');
    el.deskTitle = $('#deskTitle');
    el.modeSwitch = $('#modeSwitch');
    el.newChatBtn = $('#newChatBtn');
    el.logoutBtn = $('#logoutBtn');
    el.openEvidence = $('#openEvidence');
    el.evidenceCount = $('#evidenceCount');
    el.chatScroll = $('#chatScroll');
    el.emptyState = $('#emptyState');
    el.messages = $('#messages');
    el.composer = $('#composer');
    el.questionInput = $('#questionInput');
    el.sendBtn = $('#sendBtn');
    el.stopBtn = $('#stopBtn');
    el.composerNote = $('#composerNote');
    el.evidence = $('#evidence');
    el.closeEvidence = $('#closeEvidence');
    el.evidenceTitle = $('#evidenceTitle');
    el.confidenceCard = $('#confidenceCard');
    el.statsRow = $('#statsRow');
    el.evidenceList = $('#evidenceList');
    el.scrim = $('#scrim');
    el.dropOverlay = $('#dropOverlay');
    el.modal = $('#modal');
    el.modalTitle = $('#modalTitle');
    el.modalText = $('#modalText');
    el.modalConfirm = $('#modalConfirm');
    el.modalCancel = $('#modalCancel');
    el.toastStack = $('#toastStack');
    el.fileInput = $('#fileInput');
    el.attachInput = $('#attachInput');
    el.attachBtn = $('#attachBtn');
    el.micBtn = $('#micBtn');
    el.autoReadBtn = $('#autoReadBtn');
    el.attachmentChips = $('#attachmentChips');
    el.threadList = $('#threadList');
    el.threadCount = $('#threadCount');
    el.lightbox = $('#lightbox');
    el.lightboxImage = $('#lightboxImage');
    el.lightboxClose = $('#lightboxClose');
  }

  function bindEvents() {
    if (el.logoutBtn) {
      el.logoutBtn.addEventListener('click', function () {
        clearAuthAndRedirect();
      });
    }
    // Library + upload
    el.addFilesBtn.addEventListener('click', pickFiles);
    el.dropzone.addEventListener('click', pickFiles);
    el.dropzone.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        pickFiles();
      }
    });
    el.fileInput.addEventListener('change', function () {
      if (el.fileInput.files && el.fileInput.files.length) uploadFiles(el.fileInput.files);
      el.fileInput.value = '';
    });
    if (el.attachInput) {
      el.attachInput.addEventListener('change', function () {
        if (el.attachInput.files && el.attachInput.files.length) {
          state.attachMode = true;
          uploadFiles(el.attachInput.files);
        }
        el.attachInput.value = '';
      });
    }
    if (el.attachBtn) {
      el.attachBtn.addEventListener('click', function () {
        state.attachMode = true;
        if (el.attachInput) el.attachInput.click();
      });
    }
    if (el.micBtn) {
      el.micBtn.addEventListener('click', toggleVoice);
    }
    if (el.autoReadBtn) {
      el.autoReadBtn.addEventListener('click', function () {
        state.autoRead = !state.autoRead;
        try { window.localStorage.setItem('asuna.autoRead', state.autoRead ? '1' : '0'); } catch (error) { /* ignore */ }
        updateAutoReadUI();
      });
    }
    if (el.threadList) {
      el.threadList.addEventListener('click', function (event) {
        const remove = event.target.closest('[data-delete-thread]');
        if (remove) {
          event.stopPropagation();
          deleteThread(remove.dataset.deleteThread);
          return;
        }
        const item = event.target.closest('[data-thread]');
        if (item) loadThread(item.dataset.thread);
      });
    }
    if (el.lightboxClose) {
      el.lightboxClose.addEventListener('click', closeLightbox);
    }
    if (el.lightbox) {
      el.lightbox.addEventListener('click', function (event) {
        if (event.target === el.lightbox) closeLightbox();
      });
    }
    el.dropzone.addEventListener('dragover', function (event) {
      if (hasDraggedFiles(event)) el.dropzone.classList.add('dragover');
    });
    el.dropzone.addEventListener('dragleave', function () { el.dropzone.classList.remove('dragover'); });
    el.dropzone.addEventListener('drop', function () { el.dropzone.classList.remove('dragover'); });

    // Full-window drag and drop
    window.addEventListener('dragenter', function (event) {
      if (!hasDraggedFiles(event)) return;
      event.preventDefault();
      dragDepth += 1;
      el.dropOverlay.hidden = false;
    });
    window.addEventListener('dragover', function (event) {
      if (!hasDraggedFiles(event)) return;
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
    });
    window.addEventListener('dragleave', function (event) {
      if (!hasDraggedFiles(event)) return;
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) el.dropOverlay.hidden = true;
    });
    window.addEventListener('drop', function (event) {
      if (!hasDraggedFiles(event)) return;
      event.preventDefault();
      dragDepth = 0;
      el.dropOverlay.hidden = true;
      const files = event.dataTransfer && event.dataTransfer.files ? Array.from(event.dataTransfer.files) : [];
      if (files.length) uploadFiles(files);
    });

    // Document list
    el.docList.addEventListener('click', function (event) {
      const attach = event.target.closest('[data-attach]');
      if (attach) {
        const id = attach.dataset.attach;
        const index = state.attachments.indexOf(id);
        if (index === -1) state.attachments.push(id);
        else state.attachments.splice(index, 1);
        renderAttachments();
        renderLibrary();
        return;
      }
      const lightboxTrigger = event.target.closest('[data-lightbox]');
      if (lightboxTrigger) {
        openLightbox(lightboxTrigger.dataset.lightbox);
        return;
      }
      const remove = event.target.closest('[data-delete]');
      if (remove) openDeleteModal(remove.dataset.delete);
    });

    // Empty state
    el.emptyState.addEventListener('click', function (event) {
      const add = event.target.closest('[data-action="add-files"]');
      if (add) { pickFiles(); return; }
      const sample = event.target.closest('[data-action="add-sample"]');
      if (sample) { loadSample(); return; }
      const suggestion = event.target.closest('[data-suggestion]');
      if (suggestion) sendQuestion(suggestion.dataset.suggestion);
    });

    // Mode switch
    el.modeSwitch.addEventListener('click', function (event) {
      const button = event.target.closest('button[data-mode]');
      if (!button) return;
      const mode = button.dataset.mode;
      if (['concise', 'balanced', 'deep'].indexOf(mode) === -1) return;
      state.mode = mode;
      applyModeUI();
      persistThread();
    });

    el.newChatBtn.addEventListener('click', newThread);

    // Composer
    el.composer.addEventListener('submit', function (event) {
      event.preventDefault();
      if (state.streaming) return;
      sendQuestion(el.questionInput.value);
    });
    el.questionInput.addEventListener('input', function () {
      autoGrow();
      updateSendState();
    });
    el.questionInput.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!state.streaming) sendQuestion(el.questionInput.value);
      }
    });
    el.stopBtn.addEventListener('click', function () {
      if (state.controller) state.controller.abort();
    });

    // Messages: citations + copy
    el.messages.addEventListener('click', function (event) {
      const lightboxTrigger = event.target.closest('[data-lightbox]');
      if (lightboxTrigger) {
        openLightbox(lightboxTrigger.dataset.lightbox);
        return;
      }
      const cite = event.target.closest('.cite-chip');
      if (cite) {
        const node = cite.closest('[data-msg]');
        if (node) focusSource(node.dataset.msg, Number(cite.dataset.cite));
        return;
      }
      const copy = event.target.closest('[data-copy]');
      if (copy) copyAnswer(copy.dataset.copy, copy);
      const listen = event.target.closest('[data-listen]');
      if (listen) {
        listenAnswer(listen.dataset.listen);
        return;
      }
      const regenerate = event.target.closest('[data-regenerate]');
      if (regenerate) {
        regenerateAnswer(regenerate.dataset.regenerate);
        return;
      }
    });

    // Evidence list: expand + select card
    el.evidenceList.addEventListener('click', function (event) {
      const lightboxTrigger = event.target.closest('[data-lightbox]');
      if (lightboxTrigger) {
        openLightbox(lightboxTrigger.dataset.lightbox);
        return;
      }
      const expand = event.target.closest('.expand-btn');
      if (expand) {
        const card = expand.closest('.evidence-card');
        const excerpt = card ? card.querySelector('.source-excerpt') : null;
        if (excerpt) {
          const clamped = excerpt.classList.toggle('clamped');
          expand.textContent = clamped ? 'Show full passage' : 'Collapse passage';
        }
        return;
      }
      const card = event.target.closest('.evidence-card');
      if (card) selectSourceCard(Number(card.dataset.source));
    });
    el.evidenceList.addEventListener('keydown', function (event) {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      if (event.target.closest('.expand-btn')) return;
      const card = event.target.closest('.evidence-card');
      if (!card) return;
      event.preventDefault();
      selectSourceCard(Number(card.dataset.source));
    });

    // Drawers
    el.openLibrary.addEventListener('click', function () { openDrawer(el.library); });
    el.closeLibrary.addEventListener('click', closeDrawers);
    el.openEvidence.addEventListener('click', function () { openDrawer(el.evidence); });
    el.closeEvidence.addEventListener('click', closeDrawers);
    el.scrim.addEventListener('click', closeDrawers);
    window.addEventListener('resize', handleResize);

    // Modal
    el.modal.addEventListener('click', function (event) {
      if (event.target.closest('[data-close-modal]')) closeModal();
    });
    el.modalConfirm.addEventListener('click', confirmDelete);
    el.modalCancel.addEventListener('click', closeModal);

    // Global keys
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape') {
        if (!el.modal.hidden) { closeModal(); return; }
        closeDrawers();
        return;
      }
      if (event.key === '/' && !event.ctrlKey && !event.metaKey && !event.altKey) {
        const tag = (document.activeElement && document.activeElement.tagName || '').toLowerCase();
        if (tag !== 'textarea' && tag !== 'input') {
          event.preventDefault();
          el.questionInput.focus();
        }
      }
    });
  }

  // ------------------------------------------------------------------ boot

  function renderAttachments() {
    if (!el.attachmentChips) return;
    if (!state.attachments.length) {
      el.attachmentChips.hidden = true;
      el.attachmentChips.innerHTML = '';
      return;
    }
    el.attachmentChips.hidden = false;
    el.attachmentChips.innerHTML = state.attachments.map(function (id) {
      const doc = state.docs.find(function (item) { return item.id === id; });
      const name = doc ? doc.filename : id;
      return (
        '<span class="attachment-chip">' +
          '<svg aria-hidden="true"><use href="#i-image"/></svg>' +
          esc(name) +
          '<button type="button" class="attachment-remove" data-remove-attachment="' + esc(id) + '" aria-label="Remove attachment">&times;</button>' +
        '</span>'
      );
    }).join('');
    el.attachmentChips.querySelectorAll('[data-remove-attachment]').forEach(function (button) {
      button.addEventListener('click', function () {
        const id = button.dataset.removeAttachment;
        state.attachments = state.attachments.filter(function (item) { return item !== id; });
        renderAttachments();
        renderLibrary();
      });
    });
  }

  function stripMarkdown(text) {
    return String(text || '')
      .replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, '')
      .replace(/\*\*/g, '')
      .replace(/`/g, '')
      .replace(/^#{1,6}\s*/gm, '')
      .replace(/^[-*]\s+/gm, '')
      .replace(/\s+/g, ' ')
      .trim();
  }

  const READ_VOICE_HINTS = ['female', 'woman', 'samantha', 'victoria', 'karen', 'moira', 'tessa', 'fiona', 'veena', 'zira', 'hazel', 'susan', 'linda', 'heather', 'allison', 'ava', 'serena', 'kate', 'emily', 'salli', 'joanna', 'ivy', 'kendra', 'kimberly', 'amy', 'emma', 'olivia', 'sophia', 'isabella', 'aria', 'jenny', 'libby', 'sonia', 'natasha', 'claire', 'leah', 'rachel', 'sarah', 'lisa', 'nicole', 'michelle'];

  function pickReadVoice() {
    if (!window.speechSynthesis) return null;
    const voices = window.speechSynthesis.getVoices() || [];
    if (!voices.length) return null;
    for (let i = 0; i < READ_VOICE_HINTS.length; i++) {
      const hint = READ_VOICE_HINTS[i];
      const match = voices.find(function (v) {
        return v.name && v.name.toLowerCase().indexOf(hint) !== -1 && (!v.lang || v.lang.toLowerCase().indexOf('en') === 0);
      });
      if (match) return match;
    }
    const female = voices.find(function (v) { return v.name && /female/i.test(v.name); });
    if (female) return female;
    return voices.find(function (v) { return v.lang && v.lang.toLowerCase().indexOf('en') === 0; }) || voices[0];
  }

  let currentReadAudio = null;

  function speakWithBrowser(text) {
    if (!window.speechSynthesis) return;
    const utterance = new SpeechSynthesisUtterance(text);
    const voice = pickReadVoice();
    if (voice) utterance.voice = voice;
    utterance.rate = 1.0;
    utterance.pitch = 1.2;
    utterance.volume = 1;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
  }

  function speakText(text) {
    const spoken = stripMarkdown(text);
    if (!spoken) return;
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    if (currentReadAudio) {
      try { currentReadAudio.pause(); } catch (error) { /* ignore */ }
      currentReadAudio = null;
    }
    const url = '/api/tts?text=' + encodeURIComponent(spoken.slice(0, 1000));
    fetch(url, { headers: state.token ? { 'Authorization': 'Bearer ' + state.token } : {} })
      .then(function (response) {
        if (!response.ok) throw new Error('tts failed');
        return response.blob();
      })
      .then(function (blob) {
        const audio = new Audio(URL.createObjectURL(blob));
        currentReadAudio = audio;
        audio.play().catch(function () { speakWithBrowser(spoken); });
      })
      .catch(function () { speakWithBrowser(spoken); });
  }

  function updateAutoReadUI() {
    if (!el.autoReadBtn) return;
    el.autoReadBtn.setAttribute('aria-pressed', state.autoRead ? 'true' : 'false');
    el.autoReadBtn.textContent = 'Read: ' + (state.autoRead ? 'on' : 'off');
  }

  function openLightbox(src) {
    if (!el.lightbox || !el.lightboxImage) return;
    el.lightboxImage.src = '';
    el.lightbox.hidden = false;
    document.body.classList.add('lightbox-open');
    fetchImageObjectUrl(src).then(function (objectUrl) {
      if (el.lightboxImage) el.lightboxImage.src = objectUrl;
    }).catch(function () { /* leave empty on failure */ });
  }

  function closeLightbox() {
    if (!el.lightbox) return;
    el.lightbox.hidden = true;
    if (el.lightboxImage) el.lightboxImage.src = '';
    document.body.classList.remove('lightbox-open');
  }

  function listenAnswer(id) {
    const msg = state.messages.find(function (item) { return item.id === id; });
    if (msg && msg.content) speakText(msg.content);
  }

  function regenerateAnswer(id) {
    if (state.streaming) return;
    const index = state.messages.findIndex(function (item) { return item.id === id; });
    if (index < 1 || state.messages[index].role !== 'assistant') return;
    const userMsg = state.messages[index - 1];
    if (!userMsg || userMsg.role !== 'user') return;
    const question = userMsg.content;
    state.messages.splice(index - 1, 2);
    paintAllMessages();
    renderEvidence();
    sendQuestion(question);
  }

  function toggleVoice() {
    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (state.listening) {
      if (state.recognition) {
        try { state.recognition.stop(); } catch (error) { /* ignore */ }
      }
      if (state.mediaRecorder && state.mediaRecorder.state !== 'inactive') {
        try { state.mediaRecorder.stop(); } catch (error) { /* ignore */ }
      }
      state.listening = false;
      updateMicUI();
      return;
    }
    if (Recognition) {
      const recognition = new Recognition();
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.lang = 'en-US';
      let finalTranscript = '';
      recognition.onresult = function (event) {
        let interim = '';
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const transcript = event.results[i][0].transcript;
          if (event.results[i].isFinal) finalTranscript += transcript + ' ';
          else interim += transcript;
        }
        el.questionInput.value = (finalTranscript + interim).trim();
        autoGrow();
        updateSendState();
      };
      recognition.onerror = function () {
        state.listening = false;
        updateMicUI();
        showToast('Voice input stopped. Check microphone permission.', 'error');
      };
      recognition.onend = function () {
        state.listening = false;
        updateMicUI();
      };
      try {
        recognition.start();
        state.recognition = recognition;
        state.listening = true;
        updateMicUI();
      } catch (error) {
        showToast('Could not start voice input.', 'error');
      }
      return;
    }
    startRecordingFallback();
  }

  function updateMicUI() {
    if (!el.micBtn) return;
    el.micBtn.classList.toggle('listening', state.listening);
    el.micBtn.setAttribute('aria-pressed', state.listening ? 'true' : 'false');
  }

  async function startRecordingFallback() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast('Voice input is not supported in this browser.', 'error');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      const chunks = [];
      recorder.ondataavailable = function (event) {
        if (event.data && event.data.size) chunks.push(event.data);
      };
      recorder.onstop = async function () {
        stream.getTracks().forEach(function (track) { track.stop(); });
        state.listening = false;
        updateMicUI();
        const blob = new Blob(chunks, { type: recorder.mimeType || 'audio/webm' });
        const form = new FormData();
        form.append('file', blob, 'voice.webm');
        try {
          const data = await api('/api/transcribe', { method: 'POST', body: form });
          if (data && data.text) {
            const current = el.questionInput.value.trim();
            el.questionInput.value = current ? current + ' ' + data.text : data.text;
            autoGrow();
            updateSendState();
          }
        } catch (error) {
          showToast('Voice transcription is not available.', 'error');
        }
      };
      state.mediaRecorder = recorder;
      recorder.start();
      state.listening = true;
      updateMicUI();
      showToast('Recording… click the mic again to stop.', 'info');
    } catch (error) {
      showToast('Microphone permission was not granted.', 'error');
    }
  }

  async function init() {
    cacheDom();
    state.autoRead = window.localStorage.getItem('asuna.autoRead') === '1';
    updateAutoReadUI();
    bindEvents();
    restoreThread();
    if (!state.threads.length) {
      state.threads = [createThread()];
      state.currentThreadId = state.threads[0].id;
      loadThread(state.currentThreadId);
    }
    applyModeUI();
    paintAllMessages();
    renderEvidence();
    if (state.messages.length) {
      el.emptyState.hidden = true;
      el.emptyState.innerHTML = '';
    }
    updateSendState();
    autoGrow();
    scrollToBottom(false);

    if (state.token) {
      try {
        await Promise.all([refreshStatus(), refreshLibrary(), refreshSuggestions()]);
      } catch (error) {
        console.error(error);
        showToast('Could not load your library. Check that the server is running.', 'error');
      }
    }
    state.ready = true;
    renderEmpty();
    renderDeskTitle();
    renderEvidence();
    if (state.messages.length) {
      el.emptyState.hidden = true;
      scrollToBottom(true);
    } else {
      scrollToBottom(false);
    }
    updateSendState();
    if (window.innerWidth > 880) el.questionInput.focus();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('error', function (event) {
      const target = event.target;
      if (target && target.tagName === 'IMG') {
        const container = target.closest('.source-image');
        if (container) container.remove();
        else target.remove();
      }
    }, true);
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();

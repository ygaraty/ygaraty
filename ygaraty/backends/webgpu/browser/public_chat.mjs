// Private chat page: streaming Markdown + KaTeX LaTeX, live tok/s, context meter,
// message actions (Copy, Regenerate, Edit, Continue), and optional local history.
const $ = id => document.getElementById(id);
const IS_BROWSER = typeof window !== 'undefined' && typeof document !== 'undefined' && typeof document.body !== 'undefined';
const STORE_KEY = 'ygaraty.chat.conversations.v1';

// The session status bar's formatting is shared with the session page (/).
let barText = null;
if ($('session-bar')) import('./session_stats_view.mjs').then(view => { barText = view.barText; }, () => {});

let messages = [], conversation = crypto.randomUUID(), controller = null, ready = false, network = null;
let supportedModalities = ['text'], pendingImages = [];

function messageText(content) {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  return content.filter(p => p?.type === 'text').map(p => p.text || '').join('');
}

function messageImages(content) {
  if (!Array.isArray(content)) return [];
  return content.filter(p => p?.type === 'image_url' && p.image_url?.url).map(p => p.image_url.url);
}

function syncModalities(mods) {
  supportedModalities = Array.isArray(mods) && mods.length ? mods : ['text'];
  const allowImg = supportedModalities.includes('image');
  const fileInput = $('file');
  const attachBtn = $('attach');
  if (fileInput) {
    fileInput.accept = allowImg
      ? 'image/png,image/jpeg,image/webp,image/gif,.txt,.md,.csv,.json,.py,.js'
      : '.txt,.md,.csv,.json,.py,.js';
  }
  if (attachBtn) {
    attachBtn.title = allowImg
      ? 'Attach an image or text file (or paste an image)'
      : 'Insert a text file (32 KiB max)';
  }
}

function renderAttachments() {
  const wrap = $('attachments');
  if (!wrap) return;
  wrap.textContent = '';
  wrap.hidden = pendingImages.length === 0;
  pendingImages.forEach((url, idx) => {
    const chip = document.createElement('div');
    chip.className = 'attach-chip';
    const img = document.createElement('img');
    img.src = url;
    img.alt = 'Attached image ' + (idx + 1);
    const del = document.createElement('button');
    del.type = 'button';
    del.textContent = '×';
    del.title = 'Remove image';
    del.onclick = () => { pendingImages.splice(idx, 1); renderAttachments(); };
    chip.append(img, del);
    wrap.append(chip);
  });
}

function addImageFile(file) {
  if (!supportedModalities.includes('image')) {
    $('hint').textContent = 'This model does not support image inputs.';
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    $('hint').textContent = 'Image exceeds 16 MiB limit.';
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    if (typeof reader.result === 'string' && reader.result.startsWith('data:image/')) {
      pendingImages.push(reader.result);
      renderAttachments();
    }
  };
  reader.readAsDataURL(file);
}
let contextLimit = 32768, lastPromptTokens = 0, lastCompletionTokens = 0;
let autoScroll = true;
let apiOrigin = '';
const peers = new Map();
const enhanced = IS_BROWSER && !!document.addEventListener;

const now = () => performance.now() / 1000;
let initialPeer = new URLSearchParams(location.hash.slice(1)).get('peer');
const sharedKey = new URLSearchParams(location.hash.slice(1)).get('key');
if (sharedKey || initialPeer) {
  $('key').value = sharedKey || '';
  history.replaceState(null, '', location.pathname + location.search);
}
$('api-url').value = location.origin + '/v1';
$('send').disabled = true;

// --- Safe Markdown + KaTeX LaTeX renderer -----------------------------------

function escapeHtml(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function renderKatex(expr, displayMode) {
  const trimmed = expr.trim();
  if (!trimmed) return '';
  const k = typeof katex !== 'undefined' ? katex : (typeof window !== 'undefined' ? window.katex : null);
  if (k && typeof k.renderToString === 'function') {
    try {
      const html = k.renderToString(trimmed, {displayMode, throwOnError: false, strict: 'ignore'});
      return displayMode ? `<div class="math-block">${html}</div>` : html;
    } catch { /* fall through to escaped fallback */ }
  }
  const safe = escapeHtml(trimmed);
  return displayMode ? `<div class="math-block math-fallback">$$${safe}$$</div>` : `<span class="math-fallback">$${safe}$</span>`;
}

function formatInline(text) {
  let out = escapeHtml(text);
  // Links [label](https://...)
  out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  out = out.replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>');
  out = out.replace(/__([^_\n]+?)__/g, '<strong>$1</strong>');
  out = out.replace(/(?<!\*)\*([^*\n]+?)\*(?!\*)/g, '<em>$1</em>');
  out = out.replace(/~~([^~\n]+?)~~/g, '<del>$1</del>');
  return out;
}

// Color only recognized tokens. All model text is escaped before insertion.
function highlight(code, language) {
  if (!language) return escapeHtml(code);
  const tokens = /("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\/\/[^\n]*|#[^\n]*|\b(?:async|await|function|const|let|var|def|class|if|else|elif|for|while|in|of|import|from|return|yield|try|except|catch|throw|new|true|false|null|None|True|False|fn|pub|struct|int|void|print|select|where|order|by|as|and|or|not)\b|\b\d+(?:\.\d+)?\b)/gi;
  return code.split(tokens).map((text, i) => {
    if (i % 2 === 0) return escapeHtml(text);
    const kind = /^[#\/]/.test(text) ? 'comment' : /^['"\d]/.test(text) ? 'value' : 'key';
    return '<span class="syn-' + kind + '">' + escapeHtml(text) + '</span>';
  }).join('');
}

function codeBlock(code, language) {
  return '<div class="code-block"><div class="code-head"><span>' + escapeHtml(language || 'text') + '</span>' +
    '<button type="button" class="code-copy download">Download</button>' +
    '<button type="button" class="code-copy">Copy</button></div><pre><code>' +
    highlight(code, language) + '</code></pre></div>';
}

function renderRich(markdown, thoughtSeconds) {
  if (!markdown) return '';
  const slots = [];
  const hold = html => {
    const id = `\x00SLOT${slots.length}\x00`;
    slots.push(html);
    return id;
  };

  let src = markdown.replace(/\r\n?/g, '\n');

  // 0. Collapsible <think>...</think> reasoning blocks (including unclosed while streaming)
  src = src.replace(/<think>([\s\S]*?)(<\/think>|$)/g, (_, body, close) => {
    const trimmed = body.trim();
    if (!trimmed && close) return '';
    const openAttr = close ? '' : ' open data-thinking';
    const label = !close ? 'Thinking…' : thoughtSeconds == null ? 'Thought' : 'Thought · ' + thoughtSeconds.toFixed(1) + ' s';
    const inner = trimmed ? escapeHtml(trimmed).replace(/\n/g, '<br>') : '…';
    return hold(
      `<details class="think-block"${openAttr}><summary>${label}</summary>` +
      `<div class="think-body">${inner}</div></details>`
    );
  });

  // 1. Fenced code blocks (including an unclosed block while streaming)
  src = src.replace(/```([a-zA-Z0-9_+#.-]*)\n([\s\S]*?)(?:```|$)/g, (_, lang, code) => {
    const clean = code.replace(/\n$/, '');
    return hold(codeBlock(clean, lang));
  });

  // 2. Inline code
  src = src.replace(/`([^`\n]+)`/g, (_, code) => hold(`<code>${escapeHtml(code)}</code>`));

  // 3. Display LaTeX: $$...$$ and \[...\]
  src = src.replace(/\$\$([\s\S]+?)\$\$/g, (_, expr) => hold(renderKatex(expr, true)));
  src = src.replace(/\\\[([\s\S]+?)\\\]/g, (_, expr) => hold(renderKatex(expr, true)));

  // 4. Inline LaTeX: \(...\) and $...$ (avoiding currency like $100)
  src = src.replace(/\\\((.+?)\\\)/g, (_, expr) => hold(renderKatex(expr, false)));
  src = src.replace(/(?<![\\$\d])\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\d)/g, (m, expr) => {
    // Skip plain currency-like numbers such as "$50" or "$10 to $20"
    if (/^\d[\d,.\s]*$/.test(expr.trim())) return m;
    return hold(renderKatex(expr, false));
  });

  // 5. Block-level Markdown
  const lines = src.split('\n');
  const html = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    // Standalone placeholder block (code block or display math)
    if (/^\s*\x00SLOT\d+\x00\s*$/.test(line)) {
      html.push(line.trim());
      i++;
      continue;
    }

    // Headings
    const hm = line.match(/^(#{1,4})\s+(.*)$/);
    if (hm) {
      const level = hm[1].length;
      html.push(`<h${level}>${formatInline(hm[2])}</h${level}>`);
      i++;
      continue;
    }

    // Horizontal rule
    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
      html.push('<hr>');
      i++;
      continue;
    }

    // Table (header | sep | rows)
    if (line.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      const parseRow = r => r.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => formatInline(c.trim()));
      const headers = parseRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
        bodyRows.push(parseRow(lines[i]));
        i++;
      }
      html.push(
        `<table><thead><tr>${headers.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>` +
        bodyRows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('') +
        '</tbody></table>'
      );
      continue;
    }

    // Blockquote
    if (/^\s*>\s?/.test(line)) {
      const q = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        q.push(formatInline(lines[i].replace(/^\s*>\s?/, '')));
        i++;
      }
      html.push(`<blockquote>${q.join('<br>')}</blockquote>`);
      continue;
    }

    // Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(`<li>${formatInline(lines[i].replace(/^\s*[-*+]\s+/, ''))}</li>`);
        i++;
      }
      html.push(`<ul>${items.join('')}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${formatInline(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>`);
        i++;
      }
      html.push(`<ol>${items.join('')}</ol>`);
      continue;
    }

    // Paragraph
    const para = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^\s*\x00SLOT\d+\x00\s*$/.test(lines[i]) &&
      !/^(#{1,4}\s+|[-*+]\s+|\d+\.\s+|>\s?|([-*_])\2{2,}\s*$)/.test(lines[i])
    ) {
      para.push(formatInline(lines[i]));
      i++;
    }
    html.push(`<p>${para.join('<br>')}</p>`);
  }

  let rendered = html.join('\n');
  rendered = rendered.replace(/\x00SLOT(\d+)\x00/g, (_, idx) => slots[Number(idx)] || '');
  return rendered;
}

function setBubbleContent(bubble, text, rich = false, thoughtSeconds) {
  if (IS_BROWSER && rich && 'innerHTML' in bubble) {
    bubble.innerHTML = renderRich(text, thoughtSeconds);
  } else {
    bubble.textContent = text;
  }
}

// --- Status & Context Meter -------------------------------------------------

function setStatus(text, kind = '') {
  $('status').textContent = text;
  if ($('status').classList) $('status').className = kind;
}

function formatStats({ttft, tokens, rate, estimated}, route) {
  const parts = [];
  if (ttft != null) parts.push(`TTFT ${ttft.toFixed(2)} s`);
  parts.push(`${estimated ? "≈" : ""}${tokens} token${tokens === 1 ? '' : 's'}`);
  if (rate) parts.push(`${estimated ? "≈" : ""}${rate.toFixed(1)} tok/s`);
  if (route) parts.push(route);
  return parts.join(' · ');
}

function updateContextMeter(usedTokens = null) {
  if (!$('ctx-label') || !$('ctx-fill')) return;
  const est = usedTokens != null
    ? usedTokens
    : Math.round(messages.reduce((n, m) => n + messageText(m.content).length / 3.6 + messageImages(m.content).length * 256 + 8, 0));
  const pct = Math.min(100, Math.round((est / Math.max(contextLimit, 1)) * 100));
  const limitLabel = contextLimit >= 1024 ? `${Math.round(contextLimit / 1024)}k` : String(contextLimit);
  $('ctx-label').textContent = `${est.toLocaleString()} / ${limitLabel}`;
  $('ctx-fill').style.width = `${pct}%`;
  $('ctx-fill').style.background = pct > 85 ? 'var(--error)' : pct > 65 ? 'var(--warn)' : 'var(--accent)';
}

let statusTimer, wasReady = false, statusVersion = 0, retryButton = null;

function clearRetry() {
  retryButton?.remove();
  retryButton = null;
}

function updateRetry() {
  if (!retryButton) return;
  retryButton.disabled = !ready || !!controller;
  retryButton.textContent = ready ? 'Retry' : 'Retry when ready';
}

function workerSummary(workers) {
  const count = workers.filter(w => w.state === 'ready').length;
  return count + '/' + workers.length + (workers.length === 1 ? ' worker ready' : ' workers ready');
}

function workerPhase(worker) {
  if (worker.state === 'waiting' && wasReady) return 'Waiting to rejoin';
  if (worker.state === 'downloading' && worker.percent != null)
    return 'Downloading ' + Math.round(worker.percent) + '%';
  return ({ready: 'Ready', waiting: 'Waiting', joining: 'Joining', checking: 'Checking GPU',
    failed: 'Failed'})[worker.state] || worker.state || 'Unknown';
}

function sessionLabel(session) {
  const workers = session.details?.workers || [];
  const label = ready ? 'Ready' : waitingStatus(session);
  if (!workers.length) return label;
  const late = workers.filter(w => w.coordinator === 'late').map(w => w.stage);
  if (late.length) return 'Late heartbeat · ' + late.join(', ');
  if (ready) return workers.length > 1 ? workerSummary(workers) : label;
  if (session.details.warmed === false && workers.every(w => w.state === 'ready')) return label;
  const progress = workers.find(w => w.state === 'downloading');
  const phase = progress ? workerPhase(progress) : wasReady ? 'Reconnecting' : 'Connecting';
  return phase + ' · ' + workerSummary(workers);
}

function waitingStatus(session) {
  const workers = session.details?.workers || [];
  if (session.details?.warmed === false && workers.length &&
      workers.every(w => w.state === 'ready')) return 'Warming up…';
  if (wasReady) return 'Worker disconnected. Waiting to reconnect…';
  if (workers.some(w => ['preparing', 'loading', 'active', 'ready'].includes(w.state)))
    return 'Loading model…';
  if (workers.length === 1 && session.details.warmed === false) return 'Loading model…';
  return 'Waiting for workers…';
}
async function refreshStatus() {
  clearTimeout(statusTimer);
  const version = ++statusVersion;
  const origin = apiOrigin;
  const credential = $('key').value;
  if (!credential && !['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname)) {
    ready = false;
    setStatus('Open your private chat link or enter the API key.', 'error');
  } else {
    try {
      const headers = credential ? {Authorization: `Bearer ${credential}`} : {};
      const response = await fetch(origin + '/v1/session', {headers, redirect: 'error', signal: AbortSignal.timeout(5000)});
      if (response.status === 401) throw Error(credential ? 'API key not accepted.' : 'Open your private chat link or enter the API key.');
      if (!response.ok) throw Error('Disconnected. Reconnecting…');
      const session = await response.json();
      if (version !== statusVersion || origin !== apiOrigin || credential !== $('key').value) return;
      ready = session.state === 'ready';
      network = session.network || null;
      if (enhanced) workerPanel(session.details);
      if (session.details?.modalities) syncModalities(session.details.modalities);
      if (session.details?.context_tokens) {
        contextLimit = session.details.context_tokens;
        updateContextMeter(lastPromptTokens + lastCompletionTokens || null);
      }
      if (barText && session.details) $('session-bar').textContent = barText(session.details);
      wasReady ||= ready;
      if (!controller || !ready) {
        const late = session.details?.workers?.some(w => w.coordinator === 'late');
        setStatus(sessionLabel(session), ready && !late ? 'ready' : '');
      }
      const models = await fetch(origin + '/v1/models', {headers, redirect: 'error', signal: AbortSignal.timeout(5000)});
      if (models.ok) {
        const info = await models.json();
        if (version !== statusVersion || origin !== apiOrigin || credential !== $('key').value) return;
        $('model').value = info.data[0]?.id || '';
        if (info.data[0]?.modalities) syncModalities(info.data[0].modalities);
        if (enhanced) remember(origin, credential, $('model').value);
        else if ($('model-name')) $('model-name').textContent = $('model').value;
      }
    } catch (error) {
      if (version !== statusVersion || origin !== apiOrigin || credential !== $('key').value) return;
      ready = false;
      if (enhanced) workerPanel(null);
      setStatus(['TimeoutError', 'TypeError'].includes(error.name) ? 'Disconnected. Reconnecting…' : error.message, 'error');
    }
  }
  $('send').disabled = !ready || !!controller;
  if (enhanced) {
    $('reconnect').hidden = ready || !!controller;
    $('reconnect').disabled = false;
  }
  updateRetry();
  statusTimer = setTimeout(refreshStatus, 2000);
}
$('key').oninput = () => { ready = false; clearRetry(); $('send').disabled = true; };
$('key').onchange = refreshStatus;
refreshStatus();

// --- Local conversation history (browser only) ------------------------------

function loadConversations() {
  if (!IS_BROWSER) return [];
  try { return JSON.parse(localStorage.getItem(STORE_KEY) || '[]'); } catch { return []; }
}
function saveConversations(list) {
  if (!IS_BROWSER) return;
  try { localStorage.setItem(STORE_KEY, JSON.stringify(list.slice(0, 30))); } catch {}
}
function persistCurrent(prefix = '') {
  if (!IS_BROWSER || !messages.length) return;
  const saved = loadConversations();
  const existing = saved.find(c => c.id === conversation);
  const list = saved.filter(c => c.id !== conversation);
  const firstUser = messageText(messages.find(m => m.role === 'user')?.content) || (messageImages(messages.find(m => m.role === 'user')?.content).length ? 'Image prompt' : 'New chat');
  list.unshift({id: conversation, title: existing?.title || prefix + firstUser.slice(0, 60), archived: !!existing?.archived, updated: Date.now(), messages});
  saveConversations(list);
  renderHistoryList();
}
let archived = false;
const draftKey = id => STORE_KEY + '.draft.' + id;
const activeKey = STORE_KEY + '.active';
const welcome = $('empty')?.cloneNode?.(true);

let pendingDraft = '';
function saveDraft() {
  if (!IS_BROWSER) return;
  try {
    sessionStorage.setItem(activeKey, conversation);
    const value = $('message').value || pendingDraft;
    if (value) sessionStorage.setItem(draftKey(conversation), value);
    else sessionStorage.removeItem(draftKey(conversation));
  } catch {} // Private browsing may disable storage.
}

function draftThreads(saved) {
  const drafts = [];
  try {
    const prefix = draftKey('');
    for (let i = 0; i < sessionStorage.length; i++) {
      const key = sessionStorage.key(i);
      if (!key?.startsWith(prefix)) continue;
      const id = key.slice(prefix.length);
      if (saved.some(c => c.id === id)) continue;
      const title = sessionStorage.getItem(key).trim().slice(0, 60);
      if (title) drafts.push({id, title: 'Draft · ' + title, messages: [], draft: true});
    }
  } catch {}
  return drafts;
}

function openThread(item) {
  if (controller) return;
  conversation = item.id;
  messages = item.messages.map(m => ({...m}));
  lastPromptTokens = lastCompletionTokens = 0;
  renderWholeThread();
  if (!messages.length && welcome) $('answer').append(welcome.cloneNode(true));
  const box = $('message');
  box.value = '';
  try { box.value = sessionStorage.getItem(draftKey(item.id)) || ''; } catch {}
  box.oninput();
  renderHistoryList();
  updateContextMeter();
  if (window.matchMedia?.('(max-width:760px)').matches) sidebar(false);
  box.focus();
}

function historyButton(text, handler, className = 'msg-btn') {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = className;
  button.textContent = text;
  button.onclick = handler;
  return button;
}

function renderHistoryList() {
  const host = $('history-list');
  if (!IS_BROWSER || !host) return;
  const query = $('history-search')?.value.trim().toLowerCase() || '';
  const saved = loadConversations();
  const list = [...draftThreads(saved), ...saved].filter(c => !!c.archived === archived &&
    (!query || c.title.toLowerCase().includes(query) ||
      c.messages.some(m => messageText(m.content).toLowerCase().includes(query))));
  host.replaceChildren();
  if (!list.length) {
    const empty = document.createElement('p');
    empty.className = 'hist-empty';
    empty.textContent = query ? 'No matching chats' : archived ? 'No archived chats' : 'No conversations yet';
    host.append(empty);
  }
  for (const item of list) {
    const el = document.createElement('div');
    el.className = 'hist-item' + (item.id === conversation ? ' active' : '');
    const title = historyButton(item.title, () => openThread(item), 'hist-title');
    title.title = item.title;
    const menu = document.createElement('div');
    menu.className = 'hist-menu';
    menu.hidden = true;
    const more = historyButton('•••', () => {
      menu.hidden = !menu.hidden;
      more.setAttribute('aria-expanded', String(!menu.hidden));
    }, 'hist-action');
    more.setAttribute('aria-label', 'Actions for ' + item.title);
    more.setAttribute('aria-expanded', 'false');
    const update = changes => {
      saveConversations(loadConversations().map(c => c.id === item.id ? {...c, ...changes} : c));
      renderHistoryList();
    };
    if (!item.draft) menu.append(historyButton('Rename', () => {
      const name = window.prompt('Chat name', item.title)?.trim();
      if (name) update({title: name.slice(0, 120)});
    }), historyButton(archived ? 'Restore' : 'Archive', () => update({archived: !archived})));
    menu.append(historyButton('Delete', () => {
      if (controller || !window.confirm('Delete this conversation from this browser?')) return;
      saveConversations(loadConversations().filter(c => c.id !== item.id));
      try { sessionStorage.removeItem(draftKey(item.id)); } catch {}
      if (item.id === conversation) startNewConversation();
      else renderHistoryList();
    }));
    el.append(title, more, menu);
    host.append(el);
  }
}

// --- Clipboard & UI Controls ------------------------------------------------

async function writeClipboard(value) {
  try {
    await navigator.clipboard.writeText(value);
    return true;
  } catch {
    if (!IS_BROWSER) return false;
    const tmp = document.createElement('textarea');
    const previous = document.activeElement;
    try {
      tmp.style.cssText = 'position:fixed;opacity:0;pointer-events:none';
      tmp.value = value;
      document.body.append(tmp);
      tmp.select();
      return !!document.execCommand?.('copy');
    } catch {
      return false;
    } finally {
      tmp.remove();
      previous?.focus({preventScroll:true});
    }
  }
}

async function copyText(value, button) {
  const ok = await writeClipboard(value);
  if (button) {
    const label = button.textContent;
    button.textContent = ok ? 'Copied' : 'Copy failed';
    setTimeout(() => { button.textContent = label; }, 1500);
  }
}
async function copy(id, button) {
  if (!await writeClipboard($(id).value)) return;
  button.classList.add('copied');
  setTimeout(() => button.classList.remove('copied'), 1500);
}
for (const [button, field] of [['copy-key', 'key'], ['copy-url', 'api-url'], ['copy-model', 'model']]) {
  if ($(button)) $(button).onclick = () => copy(field, $(button));
}
if ($('show-key')) $('show-key').onclick = () => {
  const hidden = $('key').type === 'password';
  $('key').type = hidden ? 'text' : 'password';
  $('show-key').textContent = hidden ? 'Hide' : 'Show';
};
function sidebar(open) {
  $('sidebar').classList.toggle('collapsed', !open);
  $('sidebar').inert = !open;
  $('toggle-sidebar').setAttribute('aria-expanded', String(open));
  if (window.matchMedia?.('(max-width:760px)').matches) {
    document.querySelector('.shell').inert = open;
  }
  if (open) {
    renderHistoryList();
    $('history-search').focus();
  }
  else $('toggle-sidebar').focus();
}
function settings(open) {
  const drawer = $('settings-drawer');
  if (open) {
    togglePanel();
    for (const section of drawer.querySelectorAll('details')) section.open = false;
    drawer.scrollTop = 0;
  }
  drawer.hidden = !open;
  $('toggle-settings').setAttribute('aria-expanded', String(open));
  if (!open) $('toggle-settings').focus();
}
if (IS_BROWSER && document.addEventListener) {
  $('sidebar').inert = true;
  $('toggle-settings').onclick = () => settings($('settings-drawer').hidden);
  $('toggle-sidebar').onclick = () => sidebar($('sidebar').inert);
  $('close-sidebar').onclick = () => sidebar(false);
  $('history-search').oninput = renderHistoryList;
  $('archive-view').onclick = () => {
    archived = !archived;
    $('archive-view').setAttribute('aria-pressed', String(archived));
    $('archive-view').textContent = archived ? 'Active' : 'Archived';
    renderHistoryList();
  };
  const metrics = $('show-metrics');
  try { metrics.checked = localStorage.getItem('ygaraty.chat.metrics') === 'on'; } catch {}
  metrics.onchange = () => {
    document.body.classList.toggle('metrics', metrics.checked);
    $('telemetry').hidden = !metrics.checked;
    try { localStorage.setItem('ygaraty.chat.metrics', metrics.checked ? 'on' : 'off'); } catch {}
  };
  metrics.onchange();
  window.matchMedia('(max-width:760px)').addEventListener('change', () => {
    document.querySelector('.shell').inert = false;
    sidebar(false);
  });
  document.addEventListener('keydown', e => {
    if (e.isComposing) return;
    if (e.key === 'Escape') {
      if (!$('model-panel').hidden || !$('worker-panel').hidden) togglePanel();
      else if (!$('sidebar').inert) sidebar(false);
      else if (!$('settings-drawer').hidden) settings(false);
      else if (controller) controller.abort();
      else $('message').focus();
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      sidebar(true);
    } else if ((e.ctrlKey || e.metaKey) && e.key === 'End') {
      e.preventDefault();
      $('jump-bottom').click();
    }
  });
}

// Delegate code-block copy buttons & starter chips
if (IS_BROWSER && $('answer')) {
  $('answer').addEventListener('click', e => {
    const copyBtn = e.target?.closest?.('.code-copy');
    if (copyBtn) {
      const block = copyBtn.closest('.code-block');
      const code = block.querySelector('code').textContent;
      if (copyBtn.classList.contains('download')) {
        const lang = block.querySelector('span').textContent.toLowerCase();
        const extensions = new Map(Object.entries({
          python:'py', py:'py', javascript:'js', js:'js', typescript:'ts', ts:'ts',
          json:'json', sql:'sql', bash:'sh', sh:'sh', css:'css', html:'html',
          rust:'rs', go:'go', java:'java', cpp:'cpp', c:'c', ruby:'rb', yaml:'yaml',
        }));
        const a = document.createElement('a');
        a.href = URL.createObjectURL(new Blob([code], {type:'text/plain'}));
        a.download = 'snippet.' + (extensions.get(lang) || 'txt');
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      } else copyText(code, copyBtn);
      return;
    }
    const starter = e.target?.closest?.('.starter');
    if (starter && !controller) {
      $('message').value = starter.dataset.prompt || '';
      $('message').oninput();
      if (ready) $('chat').requestSubmit?.();
    }
  });
  $('answer').addEventListener('scroll', () => {
    const el = $('answer');
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    autoScroll = nearBottom;
    if ($('jump-bottom')) $('jump-bottom').hidden = nearBottom;
  });
}
if ($('jump-bottom')) $('jump-bottom').onclick = () => {
  autoScroll = true;
  scrollDown(true);
  $('jump-bottom').hidden = true;
};

// --- Thread rendering -------------------------------------------------------

function scrollDown(force = false) {
  const thread = $('answer');
  if (force || autoScroll) {
    thread.scrollTop = thread.scrollHeight;
    if ($('jump-bottom')) $('jump-bottom').hidden = true;
  }
}

function addMessage(role, text = '') {
  $('empty')?.remove?.();
  const row = document.createElement('div');
  row.className = `message ${role}`;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  const imgs = messageImages(text);
  if (imgs.length) {
    const gallery = document.createElement('div');
    gallery.className = 'msg-images';
    for (const url of imgs) {
      const im = document.createElement('img');
      im.src = url;
      im.alt = 'Attached image';
      gallery.append(im);
    }
    bubble.append(gallery);
    const body = document.createElement('div');
    setBubbleContent(body, messageText(text), role === 'assistant');
    bubble.append(body);
  } else {
    setBubbleContent(bubble, messageText(text), role === 'assistant');
  }
  row.append(bubble);
  $('answer').append(row);
  scrollDown();
  return {row, bubble};
}

function addStats(row, text) {
  const stats = document.createElement('div');
  stats.className = 'stats';
  stats.textContent = text;
  row.append(stats);
  return stats;
}

function addMessageActions(row, {role, text, index, truncated = false}) {
  if (!IS_BROWSER) return;
  const bar = document.createElement('div');
  bar.className = 'msg-actions';

  const copyBtn = document.createElement('button');
  copyBtn.type = 'button';
  copyBtn.className = 'msg-btn';
  copyBtn.textContent = 'Copy';
  copyBtn.onclick = () => copyText(text, copyBtn);
  bar.append(copyBtn);

  if (role === 'assistant') {
    if (enhanced) bar.append(historyButton('Branch', () => branch(messages.slice(0, index + 1))));
    const regen = document.createElement('button');
    regen.type = 'button';
    regen.className = 'msg-btn';
    regen.textContent = 'Regenerate';
    regen.onclick = () => {
      if (controller || !ready) return;
      // Drop this assistant reply and re-run from the preceding user turn
      const cut = typeof index === 'number' ? index : messages.length - 1;
      const lastUser = messages[cut - 1];
      if (!lastUser || lastUser.role !== 'user') return;
      messages = messages.slice(0, cut - 1);
      renderWholeThread();
      sendMessage(lastUser.content);
    };
    bar.append(regen);

    if (truncated) {
      const cont = document.createElement('button');
      cont.type = 'button';
      cont.className = 'msg-btn primary';
      cont.textContent = 'Continue';
      cont.onclick = () => {
        if (controller || !ready) return;
        sendMessage('Continue from where you stopped.');
      };
      bar.append(cont);
    }
  } else if (role === 'user') {
    const edit = document.createElement('button');
    edit.type = 'button';
    edit.className = 'msg-btn';
    edit.textContent = 'Edit';
    edit.onclick = () => {
      if (controller) return;
      const cut = typeof index === 'number' ? index : messages.length - 1;
      messages = messages.slice(0, cut);
      renderWholeThread();
      $('message').value = text;
      $('message').oninput();
      $('message').focus?.();
    };
    bar.append(edit);
  }
  row.append(bar);
}

function renderWholeThread() {
  clearRetry();
  $('answer').replaceChildren();
  messages.forEach((m, idx) => {
    if (enhanced && m.comparison) {
      const layout = comparisonLayout(addMessage('assistant'), m.comparison.names);
      finishComparison(layout, m, idx);
      return;
    }
    const {row} = addMessage(m.role, m.content);
    addMessageActions(row, {role: m.role, text: m.content, index: idx});
  });
  scrollDown(true);
}

function startNewConversation() {
  if (controller) return;
  clearRetry();
  if (IS_BROWSER && document.addEventListener) {
    $('history-search').value = '';
    if (archived) $('archive-view').click();
    openThread({id: crypto.randomUUID(), messages: []});
    return;
  }
  messages = [];
  lastPromptTokens = 0;
  lastCompletionTokens = 0;
  conversation = crypto.randomUUID();
  $('answer').replaceChildren();
  updateContextMeter(0);
  renderHistoryList();
  $('message').focus?.();
}

$('clear').onclick = startNewConversation;
if ($('new-chat-side')) $('new-chat-side').onclick = startNewConversation;
$('stop').onclick = () => controller?.abort();

$('message').onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('chat').requestSubmit?.();
  }
};
$('message').oninput = () => {
  saveDraft();
  const box = $('message');
  if (!box.style) return;
  box.style.height = 'auto';
  box.style.height = `${box.scrollHeight}px`;
};

// --- Streaming chat execution -----------------------------------------------

async function streamReply(reply, payload, origin, key, signal, primary) {
  let answer = '', completed = false, finishReason = null, chunks = 0, usage = null, first = null;
  const started = now();
  try {
    // Native Qwen4 emits usage only on request. The WebGPU API sends it by default.
    const model = peers.get(origin === location.origin ? '' : origin)?.model;
    if (model === 'qwen4') payload = {...payload, stream_options:{include_usage:true}};
    const response = await fetch(origin + '/v1/chat/completions', {
      redirect: 'error',
      method: 'POST',
      signal, credentials: 'omit',
      headers: {'Content-Type': 'application/json',
        ...(key ? {Authorization: `Bearer ${key}`} : {})},
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      let msg = 'Request failed';
      try { const err = await response.json(); msg = err.detail || err.error?.message || msg; } catch {}
      throw Error(msg);
    }
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let thoughtStart, thoughtSeconds;
    let buffered = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buffered += decoder.decode(value, {stream: true});
      let boundary;
      while ((boundary = buffered.indexOf('\n\n')) >= 0) {
        const line = buffered.slice(0, boundary);
        buffered = buffered.slice(boundary + 2);
        if (!line.startsWith('data: ') || line === 'data: [DONE]') continue;
        const chunk = JSON.parse(line.slice(6));
        if (chunk.error) throw Error(chunk.error.message);
        usage = chunk.usage || usage;
        const part = chunk.choices?.[0]?.delta?.content || '';
        if (part) {
          first ??= now();
          chunks += 1;
          answer += part;
          if (thoughtStart == null && answer.includes('<think>')) thoughtStart = now();
          if (thoughtStart != null && thoughtSeconds == null && answer.includes('</think>')) {
            thoughtSeconds = now() - thoughtStart;
          }
          setBubbleContent(reply.bubble, answer, true, thoughtSeconds);
          scrollDown();
          if (primary && $('live-stats') && chunks > 1) {
            const liveRate = (chunks - 1) / Math.max(now() - first, 0.001);
            $('live-stats').textContent = `≈${chunks} tok · ≈${liveRate.toFixed(1)} tok/s`;
          }
        }
        if (chunk.choices?.[0]?.finish_reason) {
          finishReason = chunk.choices[0].finish_reason;
          completed = true;
        }
      }
    }
    if (!completed) throw Error('Response interrupted');
    const ended = now();
    const tokens = usage?.completion_tokens || chunks;
    const rate = first != null && tokens > 1 && ended > first ? (tokens - 1) / (ended - first) : null;
    const stats = formatStats({ttft: first == null ? null : first - started, tokens, rate, estimated: !usage?.completion_tokens}, primary ? network : null);
    return {answer, stats, usage, tokens, finishReason};
  } finally {
    reply.row.classList?.remove('streaming');
  }
}

async function sendMessage(text) {
  const attached = pendingImages.slice();
  if (controller || !ready || (!text && !attached.length)) return;
  clearRetry();
  controller = new AbortController();
  pendingImages = [];
  renderAttachments();
  pendingDraft = text;
  saveDraft();
  if (enhanced) { togglePanel(); $('reconnect').hidden = true; }
  if (enhanced) $('compare-toggle').disabled = $('active-model').disabled = $('compare-model').disabled = true;
  $('send').disabled = true;
  $('stop').disabled = false;
  autoScroll = true;

  const userIndex = messages.length;
  const userContent = attached.length
    ? [...(text ? [{type: 'text', text}] : []), ...attached.map(url => ({type: 'image_url', image_url: {url}}))]
    : text;
  const pending = [...messages, {role: 'user', content: userContent}];
  const userRow = addMessage('user', userContent);
  addMessageActions(userRow.row, {role: 'user', text: messageText(userContent), index: userIndex});

  const reply = addMessage('assistant');
  reply.row.classList?.add('pending');
  reply.row.classList?.add('streaming');
  setStatus('Generating…', IS_BROWSER ? 'busy' : 'ready');

  const payload = {messages: chatTurns(pending), conversation_id: conversation, stream: true};
  const sysPrompt = $('system-prompt')?.value?.trim?.();
  if (sysPrompt) payload.messages = [{role: 'system', content: sysPrompt}, ...payload.messages];
  const maxTokEl = $('max-tokens');
  if (maxTokEl && Number(maxTokEl.value) > 0) payload.max_tokens = Number(maxTokEl.value);
  const tempEl = $('temperature');
  if (tempEl && Number(tempEl.value) > 0) {
    payload.temperature = Number(tempEl.value);
    const topPEl = $('top-p');
    if (topPEl && Number(topPEl.value) > 0 && Number(topPEl.value) <= 1) {
      payload.top_p = Number(topPEl.value);
    }
  }

  let answer = '';
  try {
    const comparison = enhanced && $('compare-model').value
      ? compare(reply, payload, controller.signal) : null;
    const resultA = await streamReply(reply, payload, apiOrigin, $('key').value, controller.signal, true);
    answer = resultA.answer;
    const {stats, usage, tokens, finishReason} = resultA;
    if (usage) {
      lastPromptTokens = usage.prompt_tokens || lastPromptTokens;
      lastCompletionTokens = usage.completion_tokens || tokens;
      updateContextMeter(lastPromptTokens + lastCompletionTokens);
    }
    messages = [...pending, {role: 'assistant', content: answer}];
    pendingDraft = '';
    saveDraft();
    if (!usage) updateContextMeter();
    persistCurrent();
    let result;
    if (comparison) {
      setStatus('Comparing…', 'busy');
      result = await comparison;
    }
    if (result) {
      const turn = messages.at(-1);
      turn.comparison = {names: result.names, alternate: result.content, stats:[stats, result.stats]};
      finishComparison(result.layout, turn, messages.length - 1);
      persistCurrent();
      scrollDown();
    } else {
      addStats(reply.row, stats);
      addMessageActions(reply.row, {
        role: 'assistant', text: answer, index: messages.length - 1,
        truncated: finishReason === 'length',
      });
    }
    setStatus('Ready', 'ready');
    if (IS_BROWSER) refreshStatus();
  } catch (error) {
    controller.abort();
    const stopped = error.name === 'AbortError';
    reply.row.classList?.add('error');
    if (!reply.bubble.textContent) setBubbleContent(reply.bubble, stopped ? 'Stopped.' : error.message, false);
    addStats(reply.row, stopped ? 'Stopped · not kept in the conversation' : `Error: ${error.message} · not kept in the conversation`);
    if (!stopped) {
      const box = $('message');
      if (!box.value) {
        box.value = text;
        box.oninput();
      }
      const retry = document.createElement('button');
      retry.type = 'button';
      retry.className = 'msg-btn';
      ready = false;
      retryButton = retry;
      const original = messages;
      retry.onclick = () => {
        if (retryButton !== retry || controller || !ready || messages !== original) return;
        if (box.value === text) { box.value = ''; box.oninput(); }
        if (enhanced) renderWholeThread();
        else { userRow.row.remove(); reply.row.remove(); }
        return sendMessage(text);
      };
      reply.row.append(retry);
    }
    setStatus(stopped ? 'Stopped' : error.message, stopped ? '' : 'error');
  } finally {
    reply.row.classList?.remove('pending');
    reply.row.classList?.remove('streaming');
    if ($('live-stats')) $('live-stats').textContent = '';
    controller = null;
    pendingDraft = '';
    saveDraft();
    if (enhanced) {
      $('compare-toggle').disabled = $('active-model').disabled = false;
      if (!$('model-panel').hidden) tabModels();
      $('reconnect').hidden = ready;
      $('compare-model').disabled = $('compare-model').options.length === 1;
    }
    $('send').disabled = !ready;
    $('stop').disabled = true;
    updateRetry();
    if (retryButton) {
      // A broken stream can precede the next worker poll. Check before enabling Retry.
      await refreshStatus();
    }
    $('message').focus?.();
  }
}

$('chat').onsubmit = async event => {
  event.preventDefault();
  const text = $('message').value.trim();
  if (controller || !ready || !text) return;
  $('message').value = '';
  $('message').oninput();
  await sendMessage(text);
};

if ($('toggle-theme') && IS_BROWSER) {
  const applyTheme = mode => {
    document.documentElement?.setAttribute?.('data-theme', mode);
    $('toggle-theme').textContent = mode === 'dark' ? 'Light' : 'Dark';
  };
  const savedTheme = (() => { try { return localStorage.getItem('ygaraty.chat.theme'); } catch { return null; } })();
  if (savedTheme === 'dark' || savedTheme === 'light') applyTheme(savedTheme);
  $('toggle-theme').onclick = () => {
    const cur = document.documentElement?.getAttribute?.('data-theme');
    const prefersDark = window.matchMedia?.('(prefers-color-scheme: dark)')?.matches;
    const isDark = cur ? cur === 'dark' : prefersDark;
    const next = isDark ? 'light' : 'dark';
    applyTheme(next);
    try { localStorage.setItem('ygaraty.chat.theme', next); } catch {}
  };
}

renderHistoryList();
updateContextMeter(0);
if (IS_BROWSER && document.addEventListener) {
  let id;
  try { id = sessionStorage.getItem(activeKey); } catch {}
  if (id) openThread(loadConversations().find(item => item.id === id) || {id, messages: []});
  else {
    const recent = loadConversations().find(item => !item.archived);
    if (recent) $('empty')?.append(historyButton('Resume last chat', () => openThread(recent)));
    $('message').focus();
  }
}

// Credentials stay in this document. Never serialize the peer map with history.
function togglePanel(id, open) {
  for (const [panel, button] of [['worker-panel','worker-toggle'], ['model-panel','switch-model']]) {
    const visible = open && panel === id;
    $(panel).hidden = !visible;
    $(button).setAttribute('aria-expanded', String(visible));
  }
  if (open) $('settings-drawer').hidden = true;
  if (open) $('toggle-settings').setAttribute('aria-expanded', 'false');
}

function panelRow(label, detail) {
  const row = document.createElement('div'), title = document.createElement('span');
  row.className = 'quick-row';
  title.textContent = label;
  if (detail) {
    const small = document.createElement('small');
    small.textContent = detail;
    title.append(small);
  }
  row.append(title);
  return row;
}

function workerPanel(details) {
  const speed = details?.stats?.tokens_per_s;
  const rate = speed?.last ?? speed?.average;
  $('worker-speed').textContent = typeof rate === 'number'
    ? rate.toFixed(1) + ' tok/s · ' + (speed.last == null ? 'average' : 'last reply') : 'No speed sample yet';
  const list = $('worker-list');
  list.replaceChildren();
  const workers = details?.workers || [];
  $('worker-summary').textContent = workers.length > 1 ? workerSummary(workers) : 'Workers';
  for (const worker of workers) {
    const parts = [worker.backend, worker.coordinator, worker.route];
    if (worker.layers?.length === 2) parts.push('layers ' + worker.layers[0] + '–' + (worker.layers[1] - 1));
    if (worker.heartbeat_age_s != null) parts.push('heartbeat ' + Math.round(worker.heartbeat_age_s) + 's ago');
    const row = panelRow('Worker ' + worker.stage + ' · ' + workerPhase(worker), parts.filter(Boolean).join(' · '));
    row.className += ' worker-row ' + (worker.coordinator === 'late' ? 'late' :
      worker.state === 'ready' ? 'ready' : worker.state === 'failed' ? 'failed' : 'pending');
    if (worker.state === 'downloading' && worker.percent != null) {
      const meter = document.createElement('progress');
      meter.max = 100;
      meter.value = worker.percent;
      meter.setAttribute('aria-label', 'Worker ' + worker.stage + ' download');
      row.children[0].append(meter);
    }
    const memory = worker.gpu_peak_bytes || worker.allocated_bytes || worker.memory_budget_bytes || worker.recommended_bytes;
    const value = document.createElement('span');
    value.textContent = memory ? (memory / 2**30).toFixed(2) + ' GiB ' +
      (worker.gpu_peak_bytes ? 'peak GPU allocation' : worker.allocated_bytes ? 'allocated at load' : worker.memory_budget_bytes ? 'worker budget' : 'recommended') : '';
    if (memory) row.append(value);
    list.append(row);
  }
  if (!list.children.length) list.textContent = 'Worker data unavailable.';
}

function tabModels() {
  const list = $('tab-models');
  list.replaceChildren();
  for (const [origin, peer] of peers) {
    const row = panelRow(peer.model, new URL(origin || location.origin).host);
    if (origin === apiOrigin) {
      const current = document.createElement('span');
      current.textContent = 'Active';
      current.className = 'current';
      row.append(current);
    } else {
      const use = historyButton('Switch', () => {
        if (controller) return;
        $('active-model').value = origin;
        $('active-model').dispatchEvent(new Event('change'));
        togglePanel();
      });
      const compare = historyButton('Compare', () => {
        if (controller) return;
        $('compare-model').value = origin || location.origin;
        syncComparison();
        togglePanel();
        settings(true);
        $('models-panel').open = true;
        $('compare-model').focus();
      });
      use.disabled = compare.disabled = !!controller;
      row.append(use, compare);
    }
    list.append(row);
  }
  if (!peers.size) list.textContent = 'Connect to your session to switch models.';
}

async function discoverSessions() {
  const list = $('local-models');
  const owner = peers.get('');
  $('discovery').hidden = !owner?.key || location.protocol !== 'http:' ||
    !['127.0.0.1','localhost','[::1]'].includes(location.hostname);
  if ($('discovery').hidden) return;
  list.textContent = 'Looking for local sessions…';
  $('refresh-models').disabled = true;
  try {
    const response = await fetch('/v1/local-sessions', {
      headers:{Authorization:'Bearer ' + owner.key}, credentials:'omit', redirect:'error',
      signal:AbortSignal.timeout(4000)
    });
    if (!response.ok) throw Error();
    const sessions = await response.json();
    list.replaceChildren();
    for (const {model, port} of sessions) {
      if (!Number.isInteger(port) || port < 1 || port > 65535 ||
          [...peers.keys()].some(url => Number(new URL(url || location.origin).port) === port)) continue;
      const row = panelRow(model, 'Port ' + port);
      const cmd = document.createElement('code');
      cmd.textContent = 'ygaraty open ' + location.port + ' --with ' + port;
      row.append(cmd, historyButton('Copy command', e => copyText(cmd.textContent, e.currentTarget)));
      list.append(row);
    }
    if (list.children.length) {
      list.prepend('Run a command in your terminal to authorize a trusted pair in a new tab.');
    } else {
      list.textContent = 'No other ready sessions found. You can also add a private link.';
    }
  } catch {
    list.textContent = 'Discovery unavailable. Use ygaraty ps or add a private link.';
  } finally {
    $('refresh-models').disabled = false;
  }
}

async function addPeer(value) {
  const {origin, key} = privateLink(value);
  const response = await fetch(origin + '/v1/models', {
    headers:{Authorization:'Bearer ' + key}, signal:AbortSignal.timeout(5000),
    credentials:'omit', redirect:'error',
  });
  if (!response.ok) throw Error();
  remember(origin, key, (await response.json()).data[0].id);
}

function remember(origin, key, model) {
  const name = model + ' · ' + new URL(origin || location.origin).host;
  const previous = peers.get(origin);
  peers.set(origin, {key, name, model});
  if (previous?.name !== name) updateModels();
}

function updateModels() {
  const active = $('active-model'), other = $('compare-model');
  const selected = other.value;
  active.replaceChildren();
  other.replaceChildren(new Option('Off', ''));
  for (const [url, item] of peers) {
    active.add(new Option(item.name, url));
    if (url !== apiOrigin) other.add(new Option(item.name, url || location.origin));
  }
  active.value = apiOrigin;
  other.value = selected;
  if (!other.value) other.selectedIndex = 0;
  other.disabled = !!controller || other.options.length === 1;
  syncComparison();
}

function syncComparison() {
  if (!$('model-panel').hidden) tabModels();
  const other = $('compare-model');
  const enabled = !!other.value;
  $('compare-note').hidden = !enabled;
  $('compare-toggle').setAttribute('aria-pressed', String(enabled));
  $('compare-toggle').textContent = enabled ? 'Stop comparing' : 'Compare';
  $('message').placeholder = enabled ? 'Ask both models…' : 'Ask anything…';
  $('session-link').value = (apiOrigin || location.origin) + '/chat#key=••••••';
  $('model-name').textContent = enabled
    ? [$('active-model'), other].map(el => el.selectedOptions[0]?.text.split(' · ')[0]).join(' vs ')
    : $('model').value;
}

function branch(turns) {
  if (controller) return;
  openThread({id: crypto.randomUUID(), messages: turns});
  persistCurrent('Branch · ');
}

// Keep number literals, duplicate keys and strings intact when aligning JSON replies.
function comparisonJSON(text) {
  const raw = (text.trim().match(/^\x60{3}(?:json)?\s*\n([\s\S]*)\n\x60{3}$/i)?.[1] ?? text).trim();
  if (!raw.startsWith('{') && !raw.startsWith('[')) return null;
  try { JSON.parse(raw); } catch { return null; }
  let depth = 0, out = '';
  const newline = () => '\n' + '  '.repeat(depth);
  // Keep short numeric arrays on one line without parsing numbers into floats.
  const tokens = raw.match(/"(?:\\.|[^"\\])*"|\[[\d.eE+,\s-]{0,48}\]|\{\s*\}|[{}[\],:]|[^\s{}[\],:"]+/g);
  for (const token of tokens) {
    if (token.length > 1 && token.startsWith('[')) {
      out += token.replace(/\s/g, '').replace(/,/g, ', ');
    } else if (token.startsWith('{') && token.endsWith('}')) {
      out += '{}';
    } else if (token === '{' || token === '[') {
      if (++depth > 48) return null;
      out += token + newline();
    } else if (token === '}' || token === ']') {
      depth--;
      out += newline() + token;
    } else if (token === ',') out += ',' + newline();
    else out += token === ':' ? ': ' : token;
  }
  return out;
}

function comparisonContent(bubble, text) {
  const json = comparisonJSON(text);
  if (json == null) return setBubbleContent(bubble, text, true);
  // Avoid interpreting JSON strings as Markdown.
  bubble.innerHTML = codeBlock(json, 'JSON');
}

// Bound the longest-common-subsequence table for long responses.
function differences(a, b) {
  if (a.length * b.length > 500000) return null;
  const width = b.length + 1;
  const table = new Uint16Array((a.length + 1) * width);
  const changed = [new Set(a.keys()), new Set(b.keys())];
  for (let i = a.length; i--;) {
    for (let j = b.length; j--;) {
      const k = i * width + j;
      table[k] = a[i] === b[j] ? 1 + table[k + width + 1] : Math.max(table[k + width], table[k + 1]);
    }
  }
  let i = 0, j = 0;
  while (i < a.length && j < b.length) {
    const k = i * width + j;
    if (a[i] === b[j]) {
      changed[0].delete(i++);
      changed[1].delete(j++);
    } else if (table[k + width] >= table[k + 1]) i++;
    else j++;
  }
  return changed;
}

function highlightComparison(pair, bubbles) {
  const groups = bubbles.map(bubble => {
    const walker = document.createTreeWalker(bubble, NodeFilter.SHOW_TEXT);
    const tokens = [];
    while (walker.nextNode()) {
      const node = walker.currentNode;
      if (node.parentElement.closest('.code-head,.katex,.think-block')) continue;
      for (const match of node.data.matchAll(/[\p{L}\p{N}_]+|[^\s]/gu)) {
        tokens.push({node, offset:match.index, value:match[0]});
        if (tokens.length > 2000) return null;
      }
    }
    return tokens;
  });
  if (groups.some(group => !group?.length)) return;
  const diff = differences(...groups.map(group => group.map(token => token.value)));
  if (!diff || !diff.some(set => set.size)) return;
  diff.forEach((indices, side) => {
    for (const index of [...indices].reverse()) {
      const {node, offset, value} = groups[side][index];
      const part = node.splitText(offset);
      part.splitText(value.length);
      const mark = document.createElement('mark');
      part.replaceWith(mark);
      mark.append(part);
    }
  });
  const label = document.createElement('label');
  const toggle = document.createElement('input');
  toggle.type = 'checkbox';
  toggle.checked = true;
  toggle.onchange = () => pair.classList.toggle('no-diff', !toggle.checked);
  label.append(toggle, 'Highlight differences');
  pair.querySelector('.pair-title').append(label);
}

function comparisonLayout(primary, names) {
  const prompt = primary.row.previousElementSibling;
  const details = document.createElement('details');
  details.className = 'shared-prompt';
  const summary = document.createElement('summary');
  const preview = document.createElement('span');
  preview.textContent = prompt.querySelector('.bubble').textContent.slice(0, 250).replace(/\n+/g, '  ·  ');
  summary.append('Your prompt', preview);
  prompt.before(details);
  details.append(summary, prompt);
  const pair = document.createElement('div');
  pair.className = 'comparison';
  const title = document.createElement('div');
  title.className = 'pair-title';
  title.textContent = 'Responses';
  primary.row.before(pair);
  const alt = addMessage('assistant', 'Waiting…');
  pair.append(title, primary.row, alt.row);
  const cards = [primary, alt];
  cards.forEach(({row}, i) => {
    const head = document.createElement('div');
    head.className = 'pair-head';
    const badge = document.createElement('span');
    badge.textContent = i ? 'B' : 'A';
    const name = document.createElement('strong');
    const host = document.createElement('small');
    const parts = names[i].split(' · ');
    host.textContent = parts.pop();
    name.textContent = parts.join(' · ');
    name.append(host);
    head.append(badge, name);
    row.prepend(head);
  });
  return {pair, cards};
}

function finishComparison({pair, cards}, turn, index) {
  const {names, stats, alternate, chosen = 0} = turn.comparison;
  const show = historyButton('Performance', () => {
    const visible = show.getAttribute('aria-expanded') !== 'true';
    show.setAttribute('aria-expanded', String(visible));
    for (const info of pair.querySelectorAll('.stats')) info.hidden = !visible;
  });
  show.setAttribute('aria-expanded', String($('show-metrics').checked));
  pair.querySelector('.pair-title').append(show);
  cards.forEach(({row, bubble}, i) => {
    const text = i === chosen ? turn.content : alternate;
    comparisonContent(bubble, text);
    const head = row.querySelector('.pair-head');
    const info = addStats(row, stats[i]);
    info.hidden = !$('show-metrics').checked;
    head.after(info);
    const actions = document.createElement('div');
    actions.className = 'pair-actions';
    if (!bubble.querySelector('.code-block:only-child')) {
      actions.append(historyButton('Copy', e => copyText(text, e.currentTarget)));
    }
    actions.append(historyButton('+ Branch', () =>
      branch([...messages.slice(0, index), {role:'assistant', content:text}])));
    const use = historyButton('Continue with ' + (i ? 'B' : 'A') + ' →', () => {
      if (controller || index !== messages.length - 1) return;
      const match = [...peers].find(([, peer]) => peer.name === names[i]);
      if (!match) {
        settings(true);
        $('models-panel').open = true;
        $('peer-note').textContent = 'Reconnect ' + names[i] + ' to continue, or branch to use the active model.';
        $('peer').focus();
        return;
      }
      if (i !== chosen) turn.comparison.alternate = turn.content;
      turn.comparison.chosen = i;
      turn.content = text;
      $('active-model').value = match[0];
      $('active-model').dispatchEvent(new Event('change'));
      persistCurrent();
      renderWholeThread();
      $('message').focus();
    }, 'msg-btn use-answer');
    actions.append(use);
    row.append(actions);
    if (turn.comparison.chosen === i) head.classList.add('chosen');
  });
  highlightComparison(pair, cards.map(card => card.bubble));
}

async function compare(primary, payload, signal) {
  const origin = $('compare-model').value;
  const peer = peers.get(origin === location.origin ? '' : origin);
  const names = [peers.get(apiOrigin).name, peer.name];
  const layout = comparisonLayout(primary, names);
  const alt = layout.cards[1];
  alt.row.classList.add('streaming');
  try {
    const {answer:content, stats} = await streamReply(
      alt, {...payload, conversation_id:crypto.randomUUID()}, origin, peer.key, signal, false
    );
    comparisonContent(alt.bubble, content);
    return {layout, names, content, stats};
  } catch {
    alt.bubble.textContent = signal.aborted ? 'Comparison stopped.' : 'Comparison failed. Check the second session.';
  }
}

function privateLink(value) {
  const url = new URL(value);
  const key = new URLSearchParams(url.hash.slice(1)).get('key');
  if (url.protocol !== 'http:' || !['127.0.0.1','localhost','[::1]'].includes(url.hostname)
      || url.username || url.password || url.search || url.pathname !== '/chat' || !key
      || url.origin === location.origin || !['127.0.0.1','localhost','[::1]'].includes(location.hostname)) throw Error();
  return {origin:url.origin, key};
}

function chatTurns(turns) {
  return turns.map(({role, content}) => ({role, content}));
}

function transcript(turns, format) {
  const rows = chatTurns(turns);
  for (const [index, row] of rows.entries()) {
    const comparison = turns[index].comparison;
    if (!comparison) continue;
    const {names, stats, chosen = 0, alternate} = comparison;
    row.comparison = {
      selected: chosen ? 'B' : 'A',
      answers: names.map((model, i) => ({
        label:i ? 'B' : 'A', model, content:i === chosen ? row.content : alternate, stats:stats[i]
      }))
    };
  }
  if (format === 'json') return JSON.stringify(rows, null, 2);
  return rows.map(({role, content, comparison}) => {
    if (!comparison) return '## ' + role + '\n\n' + content;
    const answers = comparison.answers.map(a =>
      '### ' + a.label + ' · ' + a.model + '\n\n' + a.stats + '\n\n' + a.content);
    return '## assistant · selected ' + comparison.selected + '\n\n' + answers.join('\n\n');
  }).join('\n\n');
}

async function attachment(file) {
  if (file.size > 32768 || !/\.(txt|md|csv|json|py|js)$/i.test(file.name)) throw Error();
  const body = new TextDecoder('utf-8', {fatal:true}).decode(await file.arrayBuffer());
  if (body.includes('\0')) throw Error();
  return '[' + file.name + ']\n' + body + '\n';
}

if (enhanced) {
  navigator.serviceWorker?.register('/sw.js').catch(() => {});
  $('compare-model').onchange = syncComparison;
  $('worker-toggle').onclick = () => togglePanel('worker-panel', $('worker-panel').hidden);
  $('switch-model').onclick = () => {
    togglePanel('model-panel', $('model-panel').hidden);
    if (!$('model-panel').hidden) {
      tabModels();
      discoverSessions();
    }
  };
  $('refresh-models').onclick = discoverSessions;
  $('add-session').onclick = () => {
    settings(true);
    $('models-panel').open = true;
    $('peer').focus();
  };
  $('reconnect').onclick = async () => {
    if ($('status').textContent.includes('key')) {
      settings(true);
      $('connection').open = true;
      $('key').focus();
      return;
    }
    $('reconnect').disabled = true;
    setStatus('Connecting…', 'busy');
    await refreshStatus();
  };
  if (sharedKey && initialPeer) {
    addPeer(initialPeer).catch(() => {
      settings(true);
      $('models-panel').open = true;
      $('peer-note').textContent = 'Could not connect the second session. Check ygaraty ps and try again.';
    });
  }
  initialPeer = null;
  $('compare-toggle').onclick = () => {
    if ($('compare-model').value) {
      $('compare-model').value = '';
      syncComparison();
      $('message').focus();
      return;
    }
    settings(true);
    $('models-panel').open = true;
    const target = $('compare-model').disabled ? $('peer') : $('compare-model');
    target.focus();
    target.scrollIntoView({block:'nearest'});
  };
  syncComparison();
  const peerFeedback = (message, invalid = false) => {
    $('peer-note').textContent = message;
    $('peer-note').classList.toggle('error', invalid);
    $('peer').setAttribute('aria-invalid', String(invalid));
  };
  $('peer').oninput = () => peerFeedback('');
  $('peer').onkeydown = event => {
    if (event.key === 'Enter' && !event.isComposing) {
      event.preventDefault();
      $('connect').click();
    }
  };
  for (const id of ['copy-session', 'copy-link']) {
    $(id).onclick = async () => {
      const key = $('key').value;
      const button = $(id);
      const feedback = id === 'copy-session' ? $('link-status') : $('peer-note');
      if (!key) {
        feedback.textContent = 'No key in this tab. For a background session, run ygaraty open --copy.';
        return;
      }
      const link = (apiOrigin || location.origin) + '/chat#key=' + encodeURIComponent(key);
      const ok = await writeClipboard(link);
      feedback.textContent = ok ? 'Private link copied.' : 'Copy failed. Check clipboard permissions.';
      if (ok) {
        button.classList.add('copied');
        setTimeout(() => {
          button.classList.remove('copied');
          if (feedback.textContent === 'Private link copied.') feedback.textContent = '';
        }, 1800);
      }
    };
  }
  $('connect').onclick = async () => {
    const value = $('peer').value.trim();
    $('connect').disabled = true;
    $('connect').textContent = 'Connecting…';
    $('peer').disabled = true;
    peerFeedback('');
    $('peer').value = '';
    try {
      await addPeer(value);
      peerFeedback('Model added for this tab. Choose it above to switch or compare.');
    } catch {
      peerFeedback('Use a private /chat#key=… link from another running local session.', true);
    } finally {
      $('connect').textContent = 'Add model';
      $('connect').disabled = false;
      $('peer').disabled = false;
      if ($('peer').getAttribute('aria-invalid') === 'true') $('peer').focus();
    }
  };
  $('active-model').onchange = event => {
    if (controller) { event.target.value = apiOrigin; return; }
    clearRetry();
    apiOrigin = event.target.value;
    wasReady = false;
    network = null;
    workerPanel(null);
    $('session-bar').textContent = '';
    contextLimit = 32768;
    updateContextMeter();
    setStatus('Connecting…', 'busy');
    $('key').value = peers.get(apiOrigin).key;
    $('key').type = 'password';
    $('api-url').value = (apiOrigin || location.origin) + '/v1';
    $('compare-model').value = '';
    updateModels();
    $('show-key').textContent = 'Show';
    $('model').value = peers.get(apiOrigin).model;
    syncComparison();
    ready = false;
    $('send').disabled = true;
    lastPromptTokens = lastCompletionTokens = 0;
    refreshStatus();
  };
  for (const format of ['markdown','json']) {
    $(format).onclick = () => {
      const link = document.createElement('a');
      link.download = 'chat.' + (format === 'json' ? 'json' : 'md');
      link.href = URL.createObjectURL(new Blob([transcript(messages, format)], {type:'text/plain;charset=utf-8'}));
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    };
  }
  $('attach').onclick = () => $('file').click();
  $('file').onchange = async () => {
    const file = $('file').files[0], box = $('message'), id = conversation;
    $('file').value = '';
    if (!file) return;
    if (file.type && file.type.startsWith('image/')) {
      addImageFile(file);
      box.focus();
      return;
    }
    try {
      const text = await attachment(file);
      if (id !== conversation) return;
      box.value += (box.value ? '\n' : '') + text;
      box.oninput();
      box.focus();
    } catch {
      $('hint').textContent = supportedModalities.includes('image')
        ? 'Choose an image (PNG/JPEG/WebP/GIF) or UTF-8 text file up to 32 KiB.'
        : 'Choose UTF-8 txt, md, csv, json, py or js up to 32 KiB.';
    }
  };
  $('message').addEventListener('paste', event => {
    const items = event.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type && item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) {
          event.preventDefault();
          addImageFile(file);
        }
      }
    }
  });
}

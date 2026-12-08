// Private chat page: streaming Markdown + KaTeX LaTeX, live tok/s, context meter,
// message actions (Copy, Regenerate, Edit, Continue), and optional local history.
const $ = id => document.getElementById(id);
const IS_BROWSER = typeof window !== 'undefined' && typeof document !== 'undefined' && typeof document.body !== 'undefined';
const STORE_KEY = 'ygaraty.chat.conversations.v1';

// The session status bar's formatting is shared with the session page (/).
let barText = null;
if ($('session-bar')) import('./session_stats_view.mjs').then(view => { barText = view.barText; }, () => {});

let messages = [], conversation = crypto.randomUUID(), controller = null, ready = false, network = null;
let contextLimit = 32768, lastPromptTokens = 0, lastCompletionTokens = 0;
let autoScroll = true;

const now = () => performance.now() / 1000;
const sharedKey = new URLSearchParams(location.hash.slice(1)).get('key');
if (sharedKey) {
  $('key').value = sharedKey;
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

function renderRich(markdown) {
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
    const openAttr = close ? '' : ' open';
    const label = close ? 'Thought' : 'Thinking…';
    const inner = trimmed ? escapeHtml(trimmed).replace(/\n/g, '<br>') : '…';
    return hold(
      `<details class="think-block"${openAttr}><summary>${label}</summary>` +
      `<div class="think-body">${inner}</div></details>`
    );
  });

  // 1. Fenced code blocks (including an unclosed block while streaming)
  src = src.replace(/```([a-zA-Z0-9_+#.-]*)\n([\s\S]*?)(?:```|$)/g, (_, lang, code) => {
    const clean = code.replace(/\n$/, '');
    const label = escapeHtml(lang || 'text');
    const encoded = encodeURIComponent(clean);
    return hold(
      `<div class="code-block"><div class="code-head"><span>${label}</span>` +
      `<button type="button" class="code-copy" data-code="${encoded}">Copy</button></div>` +
      `<pre><code>${escapeHtml(clean)}</code></pre></div>`
    );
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

function setBubbleContent(bubble, text, rich = false) {
  if (IS_BROWSER && rich && 'innerHTML' in bubble) {
    bubble.innerHTML = renderRich(text);
  } else {
    bubble.textContent = text;
  }
}

// --- Status & Context Meter -------------------------------------------------

function setStatus(text, kind = '') {
  $('status').textContent = text;
  if ($('status').classList) $('status').className = kind;
}

function formatStats({ttft, tokens, rate}, route) {
  const parts = [];
  if (ttft != null) parts.push(`TTFT ${ttft.toFixed(2)} s`);
  parts.push(`${tokens} token${tokens === 1 ? '' : 's'}`);
  if (rate) parts.push(`${rate.toFixed(1)} tok/s`);
  if (route) parts.push(route);
  return parts.join(' · ');
}

function updateContextMeter(usedTokens = null) {
  if (!$('ctx-label') || !$('ctx-fill')) return;
  const est = usedTokens != null
    ? usedTokens
    : Math.round(messages.reduce((n, m) => n + (m.content?.length || 0) / 3.6 + 8, 0));
  const pct = Math.min(100, Math.round((est / Math.max(contextLimit, 1)) * 100));
  const limitLabel = contextLimit >= 1024 ? `${Math.round(contextLimit / 1024)}k` : String(contextLimit);
  $('ctx-label').textContent = `${est.toLocaleString()} / ${limitLabel}`;
  $('ctx-fill').style.width = `${pct}%`;
  $('ctx-fill').style.background = pct > 85 ? 'var(--error)' : pct > 65 ? 'var(--warn)' : 'var(--accent)';
}

let statusTimer;
async function refreshStatus() {
  clearTimeout(statusTimer);
  const credential = $('key').value;
  if (!credential) {
    ready = false;
    setStatus('Open your private chat link or enter the API key.', 'error');
  } else {
    try {
      const headers = {Authorization: `Bearer ${credential}`};
      const response = await fetch('/v1/session', {headers, signal: AbortSignal.timeout(5000)});
      if (!response.ok) throw Error(response.status === 401 ? 'API key not accepted.' : 'Server unavailable. Retrying…');
      const session = await response.json();
      if (credential !== $('key').value) return;
      ready = session.state === 'ready';
      network = session.network || null;
      if (session.details?.context_tokens) {
        contextLimit = session.details.context_tokens;
        updateContextMeter(lastPromptTokens + lastCompletionTokens || null);
      }
      if (barText && session.details) $('session-bar').textContent = barText(session.details);
      if (!controller) setStatus(ready ? 'Ready' : 'Waiting for workers to open the contributor link…', ready ? 'ready' : '');
      const models = await fetch('/v1/models', {headers, signal: AbortSignal.timeout(5000)});
      if (models.ok && credential === $('key').value) {
        $('model').value = (await models.json()).data[0]?.id || '';
        if ($('model-name')) $('model-name').textContent = $('model').value;
      }
    } catch (error) {
      ready = false;
      if (!controller) setStatus(error.name === 'TimeoutError' ? 'Server unavailable. Retrying…' : error.message, 'error');
    }
  }
  $('send').disabled = !ready || !!controller;
  statusTimer = setTimeout(refreshStatus, 2000);
}
$('key').oninput = () => { ready = false; $('send').disabled = true; };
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
function persistCurrent() {
  if (!IS_BROWSER || !messages.length) return;
  const list = loadConversations().filter(c => c.id !== conversation);
  const firstUser = messages.find(m => m.role === 'user')?.content || 'New chat';
  list.unshift({id: conversation, title: firstUser.slice(0, 60), updated: Date.now(), messages});
  saveConversations(list);
  renderHistoryList();
}
function renderHistoryList() {
  const host = $('history-list');
  if (!IS_BROWSER || !host) return;
  const list = loadConversations();
  host.replaceChildren();
  for (const item of list) {
    const el = document.createElement('div');
    el.className = 'hist-item' + (item.id === conversation ? ' active' : '');
    const title = document.createElement('span');
    title.className = 'hist-title';
    title.textContent = item.title;
    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'hist-del';
    del.textContent = '✕';
    del.title = 'Delete conversation';
    del.onclick = e => {
      e.stopPropagation();
      saveConversations(loadConversations().filter(c => c.id !== item.id));
      if (item.id === conversation) startNewConversation();
      else renderHistoryList();
    };
    el.onclick = () => {
      if (controller) return;
      conversation = item.id;
      messages = item.messages.map(m => ({...m}));
      renderWholeThread();
      renderHistoryList();
      updateContextMeter();
    };
    el.append(title, del);
    host.append(el);
  }
}

// --- Clipboard & UI Controls ------------------------------------------------

async function copyText(value, button) {
  try { await navigator.clipboard.writeText(value); }
  catch {
    if (IS_BROWSER) {
      const tmp = document.createElement('textarea');
      tmp.value = value;
      document.body.append(tmp);
      tmp.select();
      document.execCommand?.('copy');
      tmp.remove();
    }
  }
  if (button) {
    const label = button.textContent;
    button.textContent = 'Copied';
    setTimeout(() => { button.textContent = label; }, 1500);
  }
}
async function copy(id, button) {
  const value = $(id).value;
  try { await navigator.clipboard.writeText(value); }
  catch {
    const input = $(id), type = input.type;
    input.type = 'text'; input.select?.(); document.execCommand?.('copy'); input.type = type;
  }
  const label = button.textContent;
  button.textContent = 'Copied'; setTimeout(() => { button.textContent = label; }, 1500);
}
for (const [button, field] of [['copy-key', 'key'], ['copy-url', 'api-url'], ['copy-model', 'model']]) {
  if ($(button)) $(button).onclick = () => copy(field, $(button));
}
if ($('show-key')) $('show-key').onclick = () => {
  const hidden = $('key').type === 'password';
  $('key').type = hidden ? 'text' : 'password';
  $('show-key').textContent = hidden ? 'Hide' : 'Show';
};
if ($('toggle-settings')) $('toggle-settings').onclick = () => {
  const d = $('settings-drawer');
  if (d) d.hidden = !d.hidden;
};
if ($('toggle-sidebar')) $('toggle-sidebar').onclick = () => $('sidebar')?.classList.toggle('collapsed');
if ($('close-sidebar')) $('close-sidebar').onclick = () => $('sidebar')?.classList.add('collapsed');

// Delegate code-block copy buttons & starter chips
if (IS_BROWSER && $('answer')) {
  $('answer').addEventListener('click', e => {
    const copyBtn = e.target?.closest?.('.code-copy');
    if (copyBtn) {
      copyText(decodeURIComponent(copyBtn.dataset.code || ''), copyBtn);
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
  if (force || autoScroll) thread.scrollTop = thread.scrollHeight;
}

function addMessage(role, text = '') {
  $('empty')?.remove?.();
  const row = document.createElement('div');
  row.className = `message ${role}`;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  setBubbleContent(bubble, text, role === 'assistant');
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
  $('answer').replaceChildren();
  messages.forEach((m, idx) => {
    const {row} = addMessage(m.role, m.content);
    addMessageActions(row, {role: m.role, text: m.content, index: idx});
  });
  scrollDown(true);
}

function startNewConversation() {
  if (controller) return;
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
  const box = $('message');
  if (!box.style) return;
  box.style.height = 'auto';
  box.style.height = `${box.scrollHeight}px`;
};

// --- Streaming chat execution -----------------------------------------------

async function sendMessage(text) {
  if (controller || !ready || !text) return;
  controller = new AbortController();
  $('send').disabled = true;
  $('stop').disabled = false;
  autoScroll = true;

  const userIndex = messages.length;
  const pending = [...messages, {role: 'user', content: text}];
  const userRow = addMessage('user', text);
  addMessageActions(userRow.row, {role: 'user', text, index: userIndex});

  const reply = addMessage('assistant');
  reply.row.classList?.add('pending');
  reply.row.classList?.add('streaming');
  setStatus('Generating…', IS_BROWSER ? 'busy' : 'ready');

  const payload = {messages: pending, conversation_id: conversation, stream: true};
  const sysPrompt = $('system-prompt')?.value?.trim?.();
  if (sysPrompt) payload.messages = [{role: 'system', content: sysPrompt}, ...pending];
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

  let answer = '', completed = false, finishReason = null, chunks = 0, usage = null, first = null;
  const started = now();
  try {
    const response = await fetch('/v1/chat/completions', {
      method: 'POST',
      signal: controller.signal,
      headers: {'Content-Type': 'application/json', Authorization: `Bearer ${$('key').value}`},
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      let msg = 'Request failed';
      try { const err = await response.json(); msg = err.detail || err.error?.message || msg; } catch {}
      throw Error(msg);
    }
    const reader = response.body.getReader(), decoder = new TextDecoder();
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
          setBubbleContent(reply.bubble, answer, true);
          scrollDown();
          if ($('live-stats') && chunks > 1) {
            const liveRate = (chunks - 1) / Math.max(now() - first, 0.001);
            $('live-stats').textContent = `${chunks} tok · ${liveRate.toFixed(1)} tok/s`;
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
    if (usage) {
      lastPromptTokens = usage.prompt_tokens || lastPromptTokens;
      lastCompletionTokens = usage.completion_tokens || tokens;
      updateContextMeter(lastPromptTokens + lastCompletionTokens);
    }
    addStats(reply.row, formatStats({ttft: first == null ? null : first - started, tokens, rate}, network));
    messages = [...pending, {role: 'assistant', content: answer}];
    addMessageActions(reply.row, {
      role: 'assistant',
      text: answer,
      index: messages.length - 1,
      truncated: finishReason === 'length',
    });
    if (!usage) updateContextMeter();
    persistCurrent();
    setStatus('Ready', 'ready');
    if (IS_BROWSER) refreshStatus();
  } catch (error) {
    controller.abort();
    const stopped = error.name === 'AbortError';
    reply.row.classList?.add('error');
    if (!answer) setBubbleContent(reply.bubble, stopped ? 'Stopped.' : error.message, false);
    addStats(reply.row, stopped ? 'Stopped · not kept in the conversation' : `Error: ${error.message} · not kept in the conversation`);
    setStatus(stopped ? 'Stopped' : error.message, stopped ? '' : 'error');
  } finally {
    reply.row.classList?.remove('pending');
    reply.row.classList?.remove('streaming');
    if ($('live-stats')) $('live-stats').textContent = '';
    controller = null;
    $('send').disabled = !ready;
    $('stop').disabled = true;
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

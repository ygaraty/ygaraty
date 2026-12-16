// Minimal browser DOM/fetch harness; no sockets or GPU.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import {randomUUID} from 'node:crypto';

const source = readFileSync(new URL('../../../ygaraty/backends/webgpu/browser/public_chat.mjs', import.meta.url), 'utf8');
const settle = () => new Promise(resolve => setImmediate(resolve));
const IDS = ['key', 'api-url', 'model', 'model-name', 'send', 'status', 'clear', 'stop', 'chat', 'message', 'answer', 'empty', 'copy-key', 'copy-url', 'copy-model', 'show-key'];

class Node {
  constructor(id) {
    this.id = id; this.value = ''; this.textContent = ''; this.disabled = false; this.type = id === 'key' ? 'password' : 'text';
    this.className = ''; this.children = []; this.parent = null; this.style = {}; this.scrollHeight = 0;
    const classes = new Set();
    this.classList = {add: c => classes.add(c), remove: c => classes.delete(c), contains: c => classes.has(c)};
  }
  append(...nodes) { for (const node of nodes) { node.parent = this; this.children.push(node); } }
  replaceChildren() { this.children = []; }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter(n => n !== this); }
  setAttribute(name, value) { this[name] = value; }
  focus() {}
}

function browser({hostname = 'ai.example.com', key = 'owner-key', state = 'unavailable', authorized = true, network = 'relay', stream} = {}) {
  const elements = Object.fromEntries(IDS.map(id => [id, new Node(id)]));
  elements.answer.append(elements.empty);
  elements.chat.requestSubmit = () => elements.chat.onsubmit({preventDefault() {}});
  const requests = [], timers = [], history = [], copied = [];
  const fixture = {state, authorized, network};
  let clock = 0;
  const helpers = runInNewContext(source + '\n;({attachment,transcript,privateLink,comparisonJSON,differences,chatTurns,settings,workerPanel})', {
    URL,
    document: {getElementById: id => elements[id], createElement: () => new Node(), execCommand: () => true},
    navigator: {clipboard: {writeText: async text => copied.push(text)}},
    performance: {now: () => (clock += 250)},
    location: {hostname, hash: key ? '#key=' + encodeURIComponent(key) : '', origin: 'https://' + hostname, pathname: '/chat', search: ''},
    history: {replaceState: (...args) => history.push(args)},
    crypto: {randomUUID}, URLSearchParams, AbortController, AbortSignal, TextDecoder,
    setTimeout: callback => { timers.push(callback); return timers.length; },
    clearTimeout: () => {},
    fetch: async (url, options) => {
      requests.push({url, options});
      if (!fixture.authorized) return new Response('{}', {status: 401});
      if (url === '/v1/session') return Response.json({state: fixture.state, details: fixture.details, network: fixture.network});
      if (url === '/v1/models') return Response.json({data: [{id: 'test-model'}]});
      if (stream) return stream(options);
      return new Response('data: {"choices":[{"delta":{"content":"Hel"}}]}\n\ndata: {"choices":[{"delta":{"content":"lo"}}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\ndata: [DONE]\n\n');
    },
  });
  const thread = () => elements.answer.children.map(row => ({
    role: row.className.replace('message ', ''),
    text: row.children[0].textContent,
    stats: row.children[1]?.textContent,
    error: row.classList.contains('error'),
  }));
  return {elements, requests, timers, history, fixture, copied, thread, helpers};
}

test('opening Settings collapses all sections without resetting field values', () => {
  const {elements, helpers} = browser();
  const sections = [{}, {}, {}];
  const drawer = elements['settings-drawer'] = {querySelectorAll: () => sections};
  for (const id of ['worker-panel', 'model-panel', 'worker-toggle', 'switch-model', 'toggle-settings']) {
    elements[id] = new Node(id);
    elements[id].setAttribute = (name, value) => { elements[id][name] = value; };
  }
  helpers.settings(true);
  for (const section of sections) section.open = true;
  drawer.scrollTop = 120;
  helpers.settings(false);
  assert.equal(drawer.hidden, true);
  helpers.settings(true);
  assert.equal(drawer.hidden, false);
  assert.equal(elements['toggle-settings']['aria-expanded'], 'true');
  assert.equal(drawer.scrollTop, 0);
  assert.ok(sections.every(section => section.open === false));
  assert.equal(elements.key.value, 'owner-key');
});

test('private link supplies key, removes fragment, waits then enables chat', async () => {
  const b = browser();
  await settle();
  assert.equal(b.elements.key.value, 'owner-key');
  assert.equal(b.history[0][2], '/chat');
  assert.equal(b.elements['api-url'].value, 'https://ai.example.com/v1');
  assert.equal(b.elements.model.value, 'test-model');
  assert.equal(b.elements['model-name'].textContent, 'test-model');
  assert.equal(b.elements.send.disabled, true);
  assert.match(b.elements.status.textContent, /Waiting for workers/);
  assert.ok(b.requests.every(r => r.options.headers.Authorization === 'Bearer owner-key'));
  b.fixture.state = 'ready';
  await b.timers.at(-1)();
  assert.equal(b.elements.send.disabled, false);
  b.fixture.state = 'unavailable';
  await b.timers.at(-1)();
  assert.equal(b.elements.send.disabled, true);
});

test('missing and incorrect owner keys do not enable sending', async () => {
  const missing = browser({key: ''});
  await settle();
  assert.equal(missing.requests.length, 0);
  assert.equal(missing.elements.send.disabled, true);
  const wrong = browser({authorized: false});
  await settle();
  assert.equal(wrong.elements.send.disabled, true);
  assert.match(wrong.elements.status.textContent, /not accepted/);
});

test('copy buttons copy the key, base URL and model; show reveals the key', async () => {
  const b = browser({state: 'ready'});
  await settle();
  await b.elements['copy-key'].onclick();
  await b.elements['copy-url'].onclick();
  await b.elements['copy-model'].onclick();
  assert.deepEqual(b.copied, ['owner-key', 'https://ai.example.com/v1', 'test-model']);
  assert.ok(b.elements['copy-key'].classList.contains('copied'));
  b.elements['show-key'].onclick();
  assert.equal(b.elements.key.type, 'text');
  b.elements['show-key'].onclick();
  assert.equal(b.elements.key.type, 'password');
});

test('messages append as a thread with terminal-style stats and keep history', async () => {
  const b = browser({state: 'ready'});
  await settle();
  b.elements.message.value = 'Hi';
  await b.elements.chat.onsubmit({preventDefault() {}});
  b.elements.message.value = 'Again';
  await b.elements.chat.onsubmit({preventDefault() {}});
  const rows = b.thread();
  assert.deepEqual(rows.map(r => [r.role, r.text]), [['user', 'Hi'], ['assistant', 'Hello'], ['user', 'Again'], ['assistant', 'Hello']]);
  // Fake clock ticks 0.25 s per read: start, first token, end.
  assert.equal(rows[1].stats, 'TTFT 0.25 s · 2 tokens · 4.0 tok/s · relay');
  assert.equal(b.elements.message.value, '');
  const calls = b.requests.filter(r => r.url === '/v1/chat/completions');
  const first = JSON.parse(calls[0].options.body), second = JSON.parse(calls[1].options.body);
  assert.equal(first.conversation_id, second.conversation_id);
  assert.deepEqual(second.messages, [{role: 'user', content: 'Hi'}, {role: 'assistant', content: 'Hello'}, {role: 'user', content: 'Again'}]);
  b.elements.clear.onclick();
  assert.equal(b.thread().length, 0);
  b.elements.message.value = 'Fresh';
  await b.elements.chat.onsubmit({preventDefault() {}});
  const third = JSON.parse(b.requests.filter(r => r.url === '/v1/chat/completions')[2].options.body);
  assert.notEqual(third.conversation_id, first.conversation_id);
  assert.deepEqual(third.messages, [{role: 'user', content: 'Fresh'}]);
});

test('failed replies are marked and left out of the history', async () => {
  const b = browser({state: 'ready', stream: () => new Response('data: {"choices":[{"delta":{"content":"Par"}}]}\n\n')});
  await settle();
  b.elements.message.value = 'Hi';
  await b.elements.chat.onsubmit({preventDefault() {}});
  const [, reply] = b.thread();
  assert.equal(b.elements.message.value, 'Hi');
  assert.equal(reply.text, 'Par');
  assert.ok(reply.error);
  assert.match(reply.stats, /Response interrupted · not kept/);
  b.elements.message.value = 'Again';
  await b.elements.chat.onsubmit({preventDefault() {}});
  const last = JSON.parse(b.requests.filter(r => r.url === '/v1/chat/completions').at(-1).options.body);
  assert.deepEqual(last.messages, [{role: 'user', content: 'Again'}]);
  assert.equal(b.elements.send.disabled, false);
});

test('markdown and inline/display LaTeX render cleanly without corrupting code or prices', async () => {
  const katexCalls = [];
  const dom = {};
  const ctx = {
    window: {
      katex: {
        renderToString(expr, opts) {
          katexCalls.push({expr, displayMode: opts.displayMode});
          return `<katex data-display="${opts.displayMode}">${expr}</katex>`;
        },
      },
    },
    document: {
      body: {},
      getElementById: id => dom[id] || (dom[id] = new Node(id)),
      createElement: () => { const n = new Node(); n.innerHTML = ''; return n; },
      execCommand: () => true,
    },
    localStorage: {getItem: () => '[]', setItem: () => {}},
    navigator: {clipboard: {writeText: async () => {}}},
    performance: {now: () => 1000},
    location: {hash: '#key=k', origin: 'https://ai.example.com', pathname: '/chat', search: ''},
    history: {replaceState: () => {}},
    crypto: {randomUUID}, URLSearchParams, AbortController, AbortSignal, TextDecoder,
    setTimeout: () => 1, clearTimeout: () => {},
    fetch: async () => Response.json({state: 'ready', data: [{id: 'qwen4'}]}),
  };
  dom.answer = new Node('answer');
  dom.answer.addEventListener = () => {};
  const html = runInNewContext(
    source + '\n;renderRich("Cost is $100. Inline $E = mc^2$ and \\\\(a+b\\\\).\\n\\n$$\\\\sum_{i=1}^n i$$\\n\\n```py\\nx = $not_math$\\n```")',
    ctx,
  );
  assert.match(html, /Cost is \$100\./);
  assert.match(html, /<katex data-display="false">E = mc\^2<\/katex>/);
  assert.match(html, /<katex data-display="false">a\+b<\/katex>/);
  assert.match(html, /<katex data-display="true">\\sum_\{i=1\}\^n i<\/katex>/);
  assert.match(html, /<pre><code>x = \$not_math\$<\/code><\/pre>/);
  assert.equal(katexCalls.length, 3);
});

test('collapsible <think> blocks render closed, streaming-open, and strip empty blocks', () => {
  const dom = {};
  const ctx = {
    window: {},
    document: {
      body: {},
      getElementById: id => dom[id] || (dom[id] = new Node(id)),
      createElement: () => { const n = new Node(); n.innerHTML = ''; return n; },
      execCommand: () => true,
    },
    localStorage: {getItem: () => '[]', setItem: () => {}},
    navigator: {clipboard: {writeText: async () => {}}},
    performance: {now: () => 1000},
    location: {hash: '#key=k', origin: 'https://ai.example.com', pathname: '/chat', search: ''},
    history: {replaceState: () => {}},
    crypto: {randomUUID}, URLSearchParams, AbortController, AbortSignal, TextDecoder,
    setTimeout: () => 1, clearTimeout: () => {},
    fetch: async () => Response.json({state: 'ready', data: [{id: 'qwen4'}]}),
  };
  dom.answer = new Node('answer');
  dom.answer.addEventListener = () => {};
  const [closed, streaming, empty, timed, code] = runInNewContext(
    source + '\n;[renderRich("<think>step 1\\nstep 2</think>\\n\\nFinal answer."), renderRich("<think>still working"), renderRich("<think>\\n\\n</think>\\n\\nHello!"), renderRich("<think>work</think>", 1.25), highlight("return 42 <script>", "py")]',
    ctx,
  );
  assert.match(closed, /<details class="think-block"><summary>Thought<\/summary>/);
  assert.match(closed, /step 1<br>step 2/);
  assert.match(closed, /Final answer\./);
  assert.match(streaming, /<details class="think-block" open data-thinking><summary>Thinking…<\/summary>/);
  assert.doesNotMatch(empty, /think-block/);
  assert.match(empty, /Hello!/);
  assert.match(timed, /Thought · 1.3 s/);
  assert.match(code, /class="syn-key">return/);
  assert.match(code, /class="syn-value">42/);
  assert.doesNotMatch(code, /<script>/);
});

test('loopback trusts server auth policy and reports warmup and recovery', async () => {
  const b = browser({hostname: 'localhost', key: '', state: 'ready'});
  await settle();
  assert.equal(b.elements.send.disabled, false);
  assert.ok(b.requests.every(r => !r.options.headers.Authorization));
  b.fixture.state = 'unavailable';
  b.fixture.details = {warmed: false, workers: [{state: 'ready'}]};
  await b.timers.at(-1)();
  assert.match(b.elements.status.textContent, /Warming/);
  b.fixture.details = {};
  await b.timers.at(-1)();
  assert.match(b.elements.status.textContent, /disconnected/);
  b.fixture.state = 'ready';
  await b.timers.at(-1)();
  assert.equal(b.elements.status.textContent, 'Ready');
  const denied = browser({hostname: '127.0.0.1', key: '', authorized: false});
  await settle();
  assert.equal(denied.elements.send.disabled, true);
});

test('retry resends one failed turn and keeps a newer draft', async () => {
  const b = browser({state: 'ready', stream: () => new Response('', {status: 409})});
  await settle();
  b.elements.message.value = 'hello';
  await b.elements.chat.onsubmit({preventDefault() {}});
  b.elements.message.value = 'draft';
  await b.elements.answer.children[1].children.at(-1).onclick();
  assert.equal(b.elements.message.value, 'draft');
  assert.equal(b.requests.filter(r => r.url === '/v1/chat/completions').length, 2);
  assert.equal(b.thread().length, 2);
});

test('split recovery keeps planned ranges, progress and an explicit retry', async () => {
  const b = browser({state: 'ready', stream: () => new Response('')});
  await settle();
  const {elements, fixture, helpers} = b;
  const completions = () => b.requests.filter(r => r.url === '/v1/chat/completions');
  const first = {stage:'A', layers:[0,14], state:'ready', backend:'vulkan'};
  const second = {stage:'B', layers:[14,48], state:'waiting'};
  fixture.details = {workers:[first, second]};
  fixture.state = 'unavailable';
  elements.message.value = 'Original prompt';
  await elements.chat.onsubmit({preventDefault() {}});
  const retry = elements.answer.children[1].children.at(-1);
  assert.match(elements.status.textContent, /Reconnecting · 1\/2 workers ready/);
  assert.equal(retry.disabled, true);
  assert.equal(elements.message.value, 'Original prompt');
  await retry.onclick();
  assert.equal(completions().length, 1);
  for (const id of ['worker-speed','worker-summary','worker-list']) elements[id] = new Node(id);
  helpers.workerPanel(fixture.details);
  const title = () => elements['worker-list'].children[1].children[0];
  assert.match(title().textContent, /Waiting to rejoin/);
  assert.match(title().children[0].textContent, /layers 14–47/);
  Object.assign(second, {state:'downloading', percent:45});
  await b.timers.at(-1)();
  helpers.workerPanel(fixture.details);
  assert.equal(title().children[1].value, 45);
  assert.match(elements.status.textContent, /Downloading 45%/);
  second.state = fixture.state = 'ready';
  await b.timers.at(-1)();
  assert.equal(elements.status.textContent, '2/2 workers ready');
  assert.equal(completions().length, 1);
  assert.equal(retry.disabled, false);
  await retry.onclick();
  assert.equal(completions().length, 2);
  assert.deepEqual(JSON.parse(completions()[1].options.body).messages,
    [{role:'user', content:'Original prompt'}]);
});

test('model links stay local and exports contain only visible turns', () => {
  const {helpers} = browser({hostname:'localhost'});
  assert.equal(helpers.privateLink('http://127.0.0.1:8000/chat#key=abc').key, 'abc');
  for (const link of ['http://localhost.evil/chat#key=abc', 'http://user@localhost/chat#key=abc', 'http://localhost/chat']) {
    assert.throws(() => helpers.privateLink(link));
  }
  const turns = [{role:'assistant',content:'hi',key:'secret'}];
  assert.equal(helpers.transcript(turns, 'markdown'), '## assistant\n\nhi');
  assert.deepEqual(JSON.parse(helpers.transcript(turns,'json')), [{role:'assistant',content:'hi'}]);
});

test('attachments require small UTF-8 text files', async () => {
  const {helpers} = browser();
  const file = {name:'test.md', size:2, arrayBuffer:async()=>Buffer.from('hi')};
  assert.equal(await helpers.attachment(file), '[test.md]\nhi\n');
  await assert.rejects(helpers.attachment({...file, size:32769}));
  await assert.rejects(helpers.attachment({...file, name:'test.exe'}));
  await assert.rejects(helpers.attachment({...file, arrayBuffer:async()=>Buffer.from([0])}));
});

test('comparison aligns fenced and raw JSON without rounding numbers or changing strings', () => {
  const {comparisonJSON} = browser().helpers;
  const raw = '{"id":9007199254740993,"text":"[ 1,2 ]","rejected":[2,3]}';
  const formatted = comparisonJSON(raw);
  assert.equal(comparisonJSON('```json\n' + raw + '\n```'), formatted);
  assert.match(formatted, /9007199254740993/);
  assert.ok(formatted.includes('"[ 1,2 ]"'));
  assert.ok(formatted.includes('"rejected": [2, 3]'));
  assert.equal(comparisonJSON('{"bad":}'), null);
  assert.equal(comparisonJSON('Here is some prose'), null);
});

test('differences skip common tokens and bound large comparisons', () => {
  const {differences} = browser().helpers;
  const [a, b] = differences(['balance','0','rejected','2'], ['balance','1','rejected']);
  assert.deepEqual([...a], [1,3]);
  assert.deepEqual([...b], [1]);
  assert.equal(differences(Array(1000), Array(1000)), null);
});

test('only the selected reply enters follow-up requests', () => {
  const {chatTurns} = browser().helpers;
  const turn = {role:'assistant', content:'B', comparison:{alternate:'A', chosen:1, names:['one','two']}};
  assert.equal(JSON.stringify(chatTurns([turn])), '[{"role":"assistant","content":"B"}]');
});

test('both replies export in model order while only the chosen answer continues', () => {
  const {helpers} = browser();
  for (const chosen of [0, 1]) {
    const answers = ['first', 'second'];
    const turns = [{role:'assistant', content:answers[chosen], comparison:{
      names:['large','small'], stats:['slow','fast'], chosen,
      alternate:answers[1-chosen], key:'secret'
    }}];
    const json = helpers.transcript(turns, 'json');
    const markdown = helpers.transcript(turns, 'markdown');
    assert.doesNotMatch(json + markdown, /secret/);
    const [row] = JSON.parse(json);
    assert.equal(row.comparison.selected, chosen ? 'B' : 'A');
    assert.deepEqual(row.comparison.answers.map(a => a.content), answers);
    assert.match(markdown, /A · large.*slow.*first.*B · small.*fast.*second/s);
    assert.deepEqual(JSON.parse(JSON.stringify(helpers.chatTurns(turns))),
      [{role:'assistant', content:answers[chosen]}]);
  }
});

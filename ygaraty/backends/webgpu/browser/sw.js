// Only the public chat shell can be read offline.
const shell = ['/chat', '/public_chat.mjs', '/session_stats_view.mjs', '/vendor/ui.css',
  '/vendor/favicon.png', '/vendor/ygaraty-symbol.svg', '/vendor/katex.min.css', '/vendor/katex.min.js'];
const cacheName = 'ygaraty-shell-v1';
self.addEventListener('install', event => {
  event.waitUntil(caches.open(cacheName).then(cache => cache.addAll(shell)));
});
self.addEventListener('fetch', event => {
  const url = new URL(event.request.url);
  if (event.request.method !== 'GET' || url.origin !== self.location.origin ||
      url.search || !shell.includes(url.pathname) || event.request.headers.has('authorization')) return;
  event.respondWith((async () => {
    const cache = await caches.open(cacheName);
    try {
      const result = await fetch(event.request);
      if (result.ok && !result.redirected) await cache.put(url.pathname, result.clone()).catch(() => {});
      return result;
    } catch {
      return (await cache.match(url.pathname)) || Response.error();
    }
  })());
});

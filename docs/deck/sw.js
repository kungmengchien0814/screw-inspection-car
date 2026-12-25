/* 巡檢螺絲車互動簡報：離線用
   - 第一次打開時把 offline.html（單一檔案）和 three.js、圖片、字型存在裝置上。
   - 打開網頁：有網路就用最新版；沒網路或 4 秒內沒回應，改用存好的 offline.html。
   - 版本號由內容算出來，任何檔案有更新就會重新存一份、刪掉舊的。 */
const PREFIX = 'screwcar-deck-', CACHE = PREFIX + '3c84ad8c3d', TIMEOUT = 4000;
const CORE = ["offline.html", "manifest.webmanifest", "favicon.svg?v=442742f48d", "icon-180.png?v=fb395ef2b7", "vendor/three.module.min.js?v=4741164ade", "vendor/OrbitControls.min.js?v=e553229795", "fonts/NotoSansTC-sub.woff2?v=75439f0415", "fonts/RobotoMono-sub.woff2?v=fac626f007", "img/car.webp?v=2e1a61e50b", "img/grout.webp?v=fc43735805", "img/grout_c.webp?v=75bb47139d", "img/labels.webp?v=baf732efd1", "img/poster.webp?v=8d2bad1b6c", "img/sheet.webp?v=74b56d73e6", "img/std_1.webp?v=00fa0035cd", "img/std_2.webp?v=2e5daf11e2", "img/std_3.webp?v=755f8574ac", "img/std_4.webp?v=a75708334e", "img/std_5.webp?v=fe78338539", "img/std_6.webp?v=5028e06168", "img/tilt_1.webp?v=5aa22a3c59", "img/tilt_2.webp?v=90ba755647", "img/tilt_3.webp?v=89a6a5e930", "img/tilt_4.webp?v=2124cb8009", "img/tilt_5.webp?v=4552668608", "img/tilt_6.webp?v=07e59b4590", "img/two.webp?v=4d5b095a56"];

self.addEventListener('install', e => {
  e.waitUntil((async () => {
    const c = await caches.open(CACHE);
    await c.addAll(CORE.map(u => new Request(u, { cache: 'reload' })));
    await self.skipWaiting();
  })());
});
self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    const old = (await caches.keys()).filter(k => k.startsWith(PREFIX) && k !== CACHE);
    await Promise.all(old.map(k => caches.delete(k)));
    await self.clients.claim();
    if (!old.length) (await self.clients.matchAll({ type: 'window' })).forEach(c => c.postMessage({ type: 'offline-ready' }));
  })());
});
self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== self.location.origin) return;
  if (req.mode !== 'navigate') {
    e.respondWith((async () => (await caches.match(req, { cacheName: CACHE })) || fetch(req))());
    return;
  }
  e.respondWith((async () => {
    try {
      const res = await Promise.race([fetch(req), new Promise((_, no) => setTimeout(() => no(new Error('timeout')), TIMEOUT))]);
      if (res.ok || res.type === 'opaqueredirect') return res;
      throw new Error(String(res.status));
    } catch (err) {
      return (await caches.match('offline.html', { cacheName: CACHE })) || fetch(req);
    }
  })());
});

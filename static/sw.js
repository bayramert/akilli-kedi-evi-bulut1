const CACHE_NAME = 'ake-shell-v2';
const SHELL_FILES = [
  '/',
  '/manifest.json',
  '/icon-192.png',
  '/icon-512.png',
  '/apple-touch-icon.png',
  '/icon.svg'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_FILES)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Canli API, kamera ve komut isteklerini asla onbellekten verme
  const dinamikYollar = [
    '/durum', '/api/', '/stream', '/kamera-ekrani', '/health',
    '/ekle', '/doldur', '/mod', '/ayar', '/dara', '/mamadur',
    '/pompa', '/sudoldur', '/sudur', '/sifirla', '/durdur', '/flas'
  ];
  if (dinamikYollar.some((p) => url.pathname === p || url.pathname.startsWith(p))) {
    return;
  }

  // Uygulama kabugu icin once ag, ag gecikirse/yoksa aninda onbellek
  event.respondWith(
    fetch(req)
      .then((res) => {
        if (res && res.status === 200) {
          const kopya = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, kopya)).catch(() => {});
        }
        return res;
      })
      .catch(() => caches.match(req).then((m) => m || caches.match('/')))
  );
});

// Uygulama kapaliyken veya ekran kilitliyken gelen VAPID Web Push bildirimleri
self.addEventListener('push', (event) => {
  let veri = {
    title: '🐱 Kamerada Kedi Algılandı!',
    body: 'Kediniz akıllı kedi evi kamerasında tespit edildi.',
    icon: '/icon-192.png',
    badge: '/icon-192.png',
    tag: 'kedi-tespit',
    url: '/'
  };

  if (event.data) {
    try {
      const gelen = event.data.json();
      veri = Object.assign(veri, gelen);
    } catch (e) {
      veri.body = event.data.text() || veri.body;
    }
  }

  event.waitUntil(
    self.registration.showNotification(veri.title, {
      body: veri.body,
      icon: veri.icon || '/icon-192.png',
      badge: veri.badge || '/icon-192.png',
      tag: veri.tag || 'kedi-tespit',
      renotify: true,
      vibrate: [220, 90, 220],
      data: { url: veri.url || '/' }
    })
  );
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const hedefUrl = (event.notification.data && event.notification.data.url) || '/';

  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((pencereListesi) => {
      for (const istemci of pencereListesi) {
        if ('focus' in istemci) {
          return istemci.focus();
        }
      }
      if (self.clients.openWindow) {
        return self.clients.openWindow(hedefUrl);
      }
    })
  );
});

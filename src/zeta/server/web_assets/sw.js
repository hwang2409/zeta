// Service worker of the hosted web app: shows Web Push alerts and opens the app on a tap.
// Served from /sw.js so its scope is the whole app. It caches nothing and handles no fetch.
const kindText = {
  completion: "Turn finished",
  error: "Turn failed",
  approval: "Approval needed",
  attention: "Needs your decision",
  fyi: "New note",
  test: "Notifications work",
};
const sessionPattern = /^[a-f0-9]{32}$/;
const itemPattern = /^[A-Za-z0-9_-]{1,64}$/;

self.addEventListener("install", () => { self.skipWaiting(); });
self.addEventListener("activate", (event) => { event.waitUntil(self.clients.claim()); });

function parse(event) {
  try {
    const data = event.data?.json();
    return data && typeof data === "object" ? data : {};
  } catch {
    return {};
  }
}

function target(data) {
  if (typeof data.attention_id === "string" && itemPattern.test(data.attention_id)) {
    return `#attention=${data.attention_id}`;
  }
  if (typeof data.session_id === "string" && sessionPattern.test(data.session_id)) {
    return `#session=${data.session_id}`;
  }
  return "";
}

self.addEventListener("push", (event) => {
  const data = parse(event);
  const kind = Object.hasOwn(kindText, data.kind) ? data.kind : "test";
  const hash = target(data);
  const title = typeof data.title === "string" ? data.title.slice(0, 80) : "";
  // The same tag as the tab's own alert (the session id), so one moment shows once.
  const tag = hash.startsWith("#attention=") ? `attention:${data.attention_id}` : (hash ? data.session_id : `zeta:${kind}`);
  event.waitUntil(self.registration.showNotification(kindText[kind], {
    body: title || "zeta",
    tag,
    icon: "/web/icon-192.png",
    data: {hash},
  }));
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const hash = typeof event.notification.data?.hash === "string" ? event.notification.data.hash : "";
  event.waitUntil((async () => {
    const windows = await self.clients.matchAll({type: "window", includeUncontrolled: true});
    const open = windows.find((client) => new URL(client.url).origin === self.location.origin);
    if (open) {
      await open.focus();
      open.postMessage({type: "zeta-open", hash});
      return;
    }
    await self.clients.openWindow(`/${hash}`);
  })());
});

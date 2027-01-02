// Web Push on this device: a phone or desktop alert when a turn ends, an approval waits, or an
// attention item needs the owner, with no tab open. Serve sends it (web_push_v1); /sw.js shows it.
// A visible tab reports presence, so serve skips push for this device and the tab alerts itself.
const $ = (id) => document.getElementById(id);

export const pushFeatures = ["web_push_v1"];

const storageKey = "zeta.push.subscription";
const baseKinds = ["attention", "completion", "error", "approval"];
const presenceEvery = 15000;
const attentionPattern = /^#attention=[A-Za-z0-9_-]{1,64}$/;

// A tapped attention alert opens the inbox (the item lists there). Runs before app.js reads the hash.
function appHash(hash) {
  return attentionPattern.test(hash) ? "#panel=inbox" : hash;
}
if (attentionPattern.test(location.hash)) {
  history.replaceState(history.state, "", location.pathname + location.search + appHash(location.hash));
}

function keyBytes(text) {
  const base = text.replace(/-/g, "+").replace(/_/g, "/");
  const raw = atob(base + "=".repeat((4 - base.length % 4) % 4));
  return Uint8Array.from(raw, (c) => c.charCodeAt(0));
}

function sameKey(buffer, text) {
  if (!buffer) return false;
  const a = new Uint8Array(buffer);
  const b = keyBytes(text);
  return a.length === b.length && a.every((value, index) => value === b[index]);
}

function isIos() {
  return /iPad|iPhone|iPod/.test(navigator.userAgent) ||
    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
}

function unsupported() {
  if (window.isSecureContext === false) return "Notifications need HTTPS or localhost.";
  if (!("serviceWorker" in navigator) || !("PushManager" in window) || typeof window.Notification !== "function") {
    return isIos() ?
      "On iPhone and iPad, add this app to the Home Screen first (Share, then Add to Home Screen), and turn notifications on there." :
      "This browser cannot receive push notifications.";
  }
  return "";
}

function section() {
  const wrap = document.createElement("section");
  wrap.className = "push";
  wrap.setAttribute("aria-labelledby", "push-title");
  wrap.innerHTML = `
    <h3 id="push-title">Notifications on this device</h3>
    <p class="help">An alert when a turn finishes or fails, an approval waits, or an attention item needs you, even with no tab open. On iPhone and iPad this works only from the Home Screen app.</p>
    <label class="push-fyi"><input type="checkbox" id="push-fyi"> Also notes (answers and decisions made for you)</label>
    <div class="device-actions push-actions">
      <button type="button" id="push-toggle">Turn on</button>
      <button type="button" id="push-test" hidden>Send test</button>
    </div>
    <p id="push-status" class="help" role="status"></p>`;
  return wrap;
}

export function pushView() {
  let link = null;
  let registration = null;
  let subscriptionId = localStorage.getItem(storageKey);
  let busy = false;
  let presenceTimer = null;
  let built = false;

  const status = (text) => { const node = $("push-status"); if (node) node.textContent = text; };

  function build() {
    if (built) return;
    const dialog = $("devices");
    if (!dialog) return;
    dialog.append(section());
    built = true;
    $("push-toggle").addEventListener("click", () => { void (subscriptionId ? turnOff() : turnOn()); });
    $("push-test").addEventListener("click", () => { void test(); });
    $("push-fyi").addEventListener("change", () => { if (subscriptionId) void turnOn(); });
  }

  function render() {
    if (!built) return;
    const reason = unsupported();
    const toggle = $("push-toggle");
    toggle.textContent = subscriptionId ? "Turn off" : "Turn on";
    toggle.disabled = busy || Boolean(reason) || window.Notification?.permission === "denied";
    toggle.setAttribute("aria-pressed", String(Boolean(subscriptionId)));
    $("push-test").hidden = !subscriptionId;
    $("push-test").disabled = busy;
    $("push-fyi").disabled = busy || Boolean(reason);
    if (reason) status(reason);
    else if (window.Notification.permission === "denied") status("Notifications are blocked for this site in the browser settings.");
  }

  function kinds() {
    return $("push-fyi")?.checked ? [...baseKinds, "fyi"] : baseKinds;
  }

  function remember(id) {
    subscriptionId = id;
    if (id) localStorage.setItem(storageKey, id);
    else localStorage.removeItem(storageKey);
  }

  async function worker() {
    registration = registration || await navigator.serviceWorker.register("/sw.js", {scope: "/"});
    return registration;
  }

  async function sync(state, {create}) {
    const config = await state.rpc.call("web_push_config", {});
    const reg = await worker();
    let subscription = await reg.pushManager.getSubscription();
    if (subscription && !sameKey(subscription.options?.applicationServerKey, config.public_key)) {
      await subscription.unsubscribe();  // made for an older key: the push service would refuse it
      subscription = null;
    }
    if (!subscription && !create) {
      remember(null);
      return;
    }
    const row = config.subscriptions.find((item) => item.subscription_id === subscriptionId);
    if (row && $("push-fyi") && !create) $("push-fyi").checked = row.kinds.includes("fyi");
    subscription = subscription || await reg.pushManager.subscribe({
      userVisibleOnly: true, applicationServerKey: keyBytes(config.public_key),
    });
    const json = subscription.toJSON();
    const result = await state.rpc.call("web_push_subscribe", {
      endpoint: json.endpoint, keys: {p256dh: json.keys.p256dh, auth: json.keys.auth}, kinds: kinds(),
    });
    if (state === link) remember(result.subscription_id);
  }

  async function turnOn() {
    const state = link;
    if (!state || busy || unsupported()) return;
    busy = true;
    render();
    status("Turning on…");
    try {
      if (window.Notification.permission === "default") await window.Notification.requestPermission();
      if (window.Notification.permission !== "granted") {
        status("Notifications were not allowed.");
        return;
      }
      await sync(state, {create: true});
      status("Notifications are on for this device.");
    } catch (error) {
      status(error?.reason === "invalid_endpoint" ?
        "This browser's push service is not reachable from zeta." : "Could not turn notifications on. Try again.");
    } finally {
      busy = false;
      render();
    }
  }

  async function turnOff() {
    const state = link;
    if (!state || busy) return;
    busy = true;
    render();
    try {
      const subscription = await (await worker()).pushManager.getSubscription();
      await subscription?.unsubscribe();
      if (subscriptionId) await state.rpc.call("web_push_unsubscribe", {subscription_id: subscriptionId});
      remember(null);
      status("Notifications are off for this device.");
    } catch {
      status("Could not turn notifications off. Try again.");
    } finally {
      busy = false;
      render();
    }
  }

  async function test() {
    const state = link;
    if (!state || busy || !subscriptionId) return;
    busy = true;
    render();
    status("Sending a test…");
    try {
      const result = await state.rpc.call("web_push_test", {subscription_id: subscriptionId});
      status(result.sent ? "Test sent. It can take a few seconds to arrive." :
        result.status === 0 ? "The push service did not answer." : `The push service refused it (${result.status}).`);
      if (result.status === 404 || result.status === 410) remember(null);
    } catch (error) {
      if (error?.reason === "unknown_subscription") remember(null);
      status("The test did not go through. Turn notifications on again.");
    } finally {
      busy = false;
      render();
    }
  }

  function presence() {
    const state = link;
    if (!state) return;
    state.rpc.call("web_presence", {visible: document.visibilityState === "visible"}).catch(() => {});
  }

  document.addEventListener("visibilitychange", presence);

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.addEventListener("message", (event) => {
      if (event.data?.type !== "zeta-open" || typeof event.data.hash !== "string") return;
      const hash = appHash(event.data.hash);
      if (hash && location.hash !== hash) location.hash = hash;
    });
  }

  return {
    attach(next) {
      link = next && next.features?.includes("web_push_v1") ? next : null;
      clearInterval(presenceTimer);
      presenceTimer = null;
      if (!link) return;
      build();
      render();
      presence();
      presenceTimer = setInterval(() => { if (document.visibilityState === "visible") presence(); }, presenceEvery);
      if (!unsupported() && window.Notification.permission === "granted") {
        // heal: re-send a live subscription (same endpoint, same id) so serve has its current keys
        sync(link, {create: false}).then(render, () => {});
      }
    },
  };
}

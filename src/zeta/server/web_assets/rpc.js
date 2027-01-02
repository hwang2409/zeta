// One same-origin socket. Requests are bounded. Serve admits the socket by its origin and
// browser identity (this Mac's user, or an allowed tailnet login), so it carries no credential.
export function openSocket(onClose, onEvent) {
  const url = new URL("/web/socket", location.origin);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(url, ["zeta.v1"]);
  const pending = new Map();
  const timeout = 10000;
  const listReadTimeout = 30000;
  const listReadMethods = new Set([
    "list_sessions", "list_projects", "child_run_list",
    "state_projects", "state_sessions", "state_attention", "state_inbox",
  ]);
  let sequence = 0;
  const ready = new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error("Upgrade timed out"));
      socket.close();
    }, timeout);
    socket.addEventListener("open", () => {
      clearTimeout(timer);
      if (socket.protocol === "zeta.v1") resolve();
      else {
        reject(new Error("Unexpected WebSocket protocol"));
        socket.close();
      }
    }, {once: true});
    socket.addEventListener("close", () => {
      clearTimeout(timer);
      reject(new Error("Upgrade failed"));
    }, {once: true});
  });
  socket.addEventListener("message", ({data}) => {
    let response;
    try {
      response = JSON.parse(data);
    } catch {
      socket.close();
      return;
    }
    if (response?.jsonrpc !== "2.0") return;
    if (response.id === undefined && response.method === "event") {
      onEvent?.(response.params);
      return;
    }
    const entry = pending.get(response.id);
    if (!entry) return;
    pending.delete(response.id);
    clearTimeout(entry.timer);
    if (response.error) entry.reject({code: response.error.code, reason: response.error.data?.code, data: response.error.data});
    else entry.resolve(response.result);
  });
  socket.addEventListener("close", (event) => {
    // 4401 device_revoked: the owner signed this device out; the app stops and never retries
    if (event.code === 4401) window.dispatchEvent(new CustomEvent("zeta-device-revoked"));
    for (const entry of pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(new Error("Connection closed"));
    }
    pending.clear();
    onClose();
  });
  return {
    ready,
    close: () => socket.close(),
    call(method, params, {timeoutMs} = {}) {
      if (socket.readyState !== WebSocket.OPEN) return Promise.reject(new Error("Offline"));
      const id = ++sequence;
      const limit = timeoutMs ?? (listReadMethods.has(method) ? listReadTimeout : timeout);
      return new Promise((resolve, reject) => {
        socket.send(JSON.stringify({jsonrpc: "2.0", id, method, params}));
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error("Request timed out"));
        }, limit);
        pending.set(id, {resolve, reject, timer});
      });
    },
  };
}

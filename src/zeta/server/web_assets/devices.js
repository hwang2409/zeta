// Devices: this Mac and every tailnet device that opened the app. The owner signs one out
// (its sockets close with 4401 and it is refused) or allows it again. This Mac cannot be signed out.
const $ = (id) => document.getElementById(id);
const dateFormat = new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeStyle: "short"});

export const devicesFeatures = ["web_devices_v2"];
// The open list follows changes made elsewhere (the CLI, another tab, a new device).
const pollMs = 5000;

function seen(stamp) {
  const when = new Date(stamp);
  return Number.isNaN(when.getTime()) ? "" : `last seen ${dateFormat.format(when)}`;
}

function tag(text, kind) {
  const span = document.createElement("span");
  span.className = "device-tag";
  span.dataset.kind = kind;
  // The separator keeps the name and the tag apart for screen readers.
  const separator = document.createElement("span");
  separator.className = "visually-hidden";
  separator.textContent = ", ";
  span.append(separator, text);
  return span;
}

// Seen from a tailnet device, "This Mac" would name the viewer's device; name the Mac by its host instead.
function localLabel(rows) {
  const viewerIsLocal = rows.some((row) => row.device_id === "local" && row.current);
  const host = location.hostname.split(".")[0] || location.hostname;
  return viewerIsLocal || !host ? "This Mac" : `${host} (the Mac running zeta)`;
}

function button(text, onClick, className = "") {
  const node = document.createElement("button");
  node.type = "button";
  node.textContent = text;
  if (className) node.className = className;
  node.addEventListener("click", onClick);
  return node;
}

export function devicesView() {
  const dialog = $("devices");
  const opener = $("open-devices");
  let link = null;
  let rows = [];
  let confirming = null;
  let busy = false;
  let seq = 0;
  let poll = null;

  const status = (text) => { $("devices-status").textContent = text; };

  function render() {
    const list = $("devices-rows");
    const focused = document.activeElement?.dataset?.focusKey;
    const macLabel = localLabel(rows);
    const items = rows.map((row) => {
      const item = document.createElement("li");
      item.className = "device-row";
      item.dataset.device = row.device_id;
      if (row.blocked) item.dataset.blocked = "true";
      const main = document.createElement("div");
      const name = document.createElement("span");
      name.className = "device-name";
      name.textContent = row.device_id === "local" ? macLabel : row.label;
      main.append(name);
      if (row.current) main.append(tag("This device", "current"));
      if (row.blocked) main.append(tag("Signed out", "blocked"));
      const meta = document.createElement("span");
      meta.className = "device-meta";
      meta.textContent = row.device_id === "local" ? "Opened in a browser on the Mac running zeta" :
        [row.login, seen(row.last_seen_at)].filter(Boolean).join(" · ");
      main.append(meta);
      const actions = document.createElement("div");
      actions.className = "device-actions";
      if (row.device_id === "local") {
        const note = document.createElement("p");
        note.className = "help";
        note.textContent = "Cannot be signed out";
        actions.append(note);
      } else if (row.blocked) {
        const allow = button("Allow again", () => act("device_allow", row, `Allowed ${row.label} again.`));
        allow.dataset.focusKey = `allow:${row.device_id}`;
        actions.append(allow);
      } else if (confirming === row.device_id) {
        const question = document.createElement("p");
        question.className = "help";
        question.className = "help device-question";
        question.textContent = row.current ? "Sign out this device? This tab closes." : "Sign out?";
        const yes = button("Sign out", () => act("device_revoke", row, `Signed out ${row.label}.`), "device-danger");
        yes.dataset.focusKey = `confirm:${row.device_id}`;
        const no = button("Cancel", () => { confirming = null; render(); focusKey(`revoke:${row.device_id}`); });
        actions.append(question, yes, no);
      } else {
        const revoke = button("Sign out", () => { confirming = row.device_id; render(); focusKey(`confirm:${row.device_id}`); });
        revoke.dataset.focusKey = `revoke:${row.device_id}`;
        actions.append(revoke);
      }
      for (const control of actions.querySelectorAll("button")) control.setAttribute("aria-disabled", String(busy));
      item.append(main, actions);
      return item;
    });
    if (!rows.some((row) => row.device_id !== "local") && rows.length) {
      const empty = document.createElement("li");
      empty.className = "device-empty help";
      empty.textContent = "No tailnet device has opened the web app yet.";
      items.push(empty);
    }
    list.replaceChildren(...items);
    if (focused) focusKey(focused);
  }

  function focusKey(key) {
    const target = dialog.querySelector(`[data-focus-key="${CSS.escape(key)}"]`);
    if (target) target.focus();
    return Boolean(target);
  }

  async function load({quiet = false} = {}) {
    const state = link;
    const mine = ++seq;
    if (!state) return;
    if (!quiet) status("Loading devices…");
    try {
      const result = await state.rpc.call("device_list", {});
      if (state !== link || mine !== seq) return;
      if (!Array.isArray(result?.devices)) throw new Error("Invalid device list");
      rows = result.devices;
      if (!quiet) status("");
      render();
    } catch {
      if (state === link && mine === seq && !quiet) status("Could not load devices. Close and open the list to try again.");
    }
  }

  function stopPolling() {
    clearInterval(poll);
    poll = null;
  }

  async function act(method, row, done) {
    const state = link;
    if (!state || busy) return;
    busy = true;
    confirming = null;
    render();
    status(method === "device_revoke" ? `Signing out ${row.label}…` : `Allowing ${row.label}…`);
    try {
      const result = await state.rpc.call(method, {device_id: row.device_id});
      if (state !== link) return;
      const changed = method === "device_revoke" ? result?.revoked : result?.allowed;
      busy = false;
      await load();
      status(changed ? done : `${row.label} is no longer on the list.`);
      // Keep the keyboard place: the row's new button, else Close.
      const nextKey = method === "device_revoke" ? `allow:${row.device_id}` : `revoke:${row.device_id}`;
      if (dialog.open && !focusKey(nextKey)) $("devices-close").focus();
    } catch (error) {
      if (state !== link) return;
      busy = false;
      render();
      status(error?.reason === "cannot_revoke_local" ? "This Mac cannot be signed out." : "The change did not go through. Try again.");
    }
  }

  function attach(next) {
    link = next && next.requests.includes("device_list") ? next : null;
    opener.hidden = !link;
    if (!link && dialog.open) dialog.close();
  }

  opener.addEventListener("click", () => {
    if (!link) return;
    confirming = null;
    rows = [];
    render();
    dialog.showModal();
    void load();
    stopPolling();
    poll = setInterval(() => { if (!busy && confirming === null) void load({quiet: true}); }, pollMs);
  });
  $("devices-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => {
    stopPolling();
    confirming = null;
    seq++;
    if (!opener.hidden) opener.focus();
  });

  return {attach};
}

import {openSocket} from "./rpc.js";
import {workspace, workFeatures} from "./workspace.js";
import {inboxView, inboxFeatures} from "./inbox.js";
import {resumeView, resumeFeatures} from "./resume.js";
import {childrenView} from "./children.js";
import {notifyView, notifyFeatures} from "./notify.js";
import {sessionsList, sessionsFeatures} from "./sessions-list.js";
import {shell} from "./shell.js";
import {devicesView, devicesFeatures} from "./devices.js";

const $ = (id) => document.getElementById(id);
const features = ["web_identity_v1", "multi_controller", "list_sessions_paging", "serve_observers", "projects", "child_runs",
  ...sessionsFeatures, ...workFeatures, ...inboxFeatures, ...resumeFeatures, ...notifyFeatures, ...devicesFeatures];
const sessionIdPattern = /^[a-f0-9]{32}$/;
const validPanels = new Set(["approvals", "children"]);
const validViews = new Set(["sessions", "inbox"]);
let current;
// Reconnect backoff: cap at 5 s while visible so serve restarts recover quickly,
// and up to 30 s while backgrounded.
const visibleRetryDelays = [1000, 2000, 3000, 5000];
const hiddenRetryDelays = [1000, 2000, 4000, 8000, 15000, 30000];
let retryTimer = null;
let retryTick = null;
let retryCount = 0;
let everConnected = false;
let signedInAs = "";
let signedInKind = "";

// A route is one view; the sessions view can carry an open session and its panel.
function normalizeRoute(route) {
  const view = validViews.has(route?.view) ? route.view : "sessions";
  if (view !== "sessions") return {view, session: null, panel: null, child: null};
  const session = typeof route?.session === "string" && sessionIdPattern.test(route.session) ? route.session : null;
  const rawChild = typeof route?.child === "string" ? route.child : "";
  const child = session && rawChild ? rawChild : null;
  const rawPanel = typeof route?.panel === "string" ? route.panel : "";
  const panel = session && validPanels.has(rawPanel) ? rawPanel : (session && child ? "children" : null);
  return {view, session, panel, child: panel === "children" ? child : null};
}

function parseHash(hash) {
  const raw = typeof hash === "string" && hash.startsWith("#") ? hash.slice(1) : "";
  if (!raw) return normalizeRoute(null);
  const params = new URLSearchParams(raw);
  return normalizeRoute({view: params.get("view"), session: params.get("session"), panel: params.get("panel"), child: params.get("child")});
}

function buildHash(route) {
  const params = new URLSearchParams();
  if (route.view !== "sessions") params.set("view", route.view);
  if (route.session) params.set("session", route.session);
  if (route.panel) params.set("panel", route.panel);
  if (route.session && route.panel === "children" && route.child) params.set("child", route.child);
  const text = params.toString();
  return text ? `#${text}` : "";
}

const sameRoute = (a, b) => a.view === b.view && a.session === b.session && a.panel === b.panel && a.child === b.child;
let navState = parseHash(location.hash);
let pendingRoute = (navState.session || navState.view !== "sessions") ? {...navState} : null;
let suppressHistory = false;
let routeSeq = 0;
const app = shell();

function pushNav(next, {replace = false} = {}) {
  const normalized = normalizeRoute(next);
  if (suppressHistory && !replace) {
    navState = normalized;
    return;
  }
  if (sameRoute(normalized, navState)) return;
  navState = normalized;
  routeSeq++; // A user navigation supersedes a pending history route.
  const url = location.pathname + location.search + buildHash(normalized);
  history[replace ? "replaceState" : "pushState"]({zetaNav: true, ...normalized}, "", url);
}

const knownSessions = new Map();
function rememberCatalogRows(rows) {
  if (!Array.isArray(rows)) return;
  for (const row of rows) {
    if (row && typeof row.session_id === "string" && row.session_id) {
      knownSessions.set(row.session_id, {...knownSessions.get(row.session_id), ...row});
    }
  }
}

const inbox = inboxView();
const children = childrenView((panel, child, options) => {
  pushNav({session: work.viewingSession ? work.id : null, panel, child}, options);
});
const resume = resumeView(async (candidate) => {
  if (!current?.connected || work.busy) return;
  const state = current;
  const fresh = await findSessionRow(state, candidate.session_id);
  if (state !== current || !state.connected || work.busy) return;
  children.close(false, {fromHistory: true});
  work.resume(fresh ? {...candidate, ...fresh} : candidate);
}, (sessionId) => knownSessions.get(sessionId) ?? null);
const notify = notifyView(
  (sessionId) => openSessionRoute(sessionId),
  (sessionId) => Boolean(navState.view === "sessions" && work.viewingSession && work.id === sessionId && !children.isOpen()),
);
const sessions = sessionsList({
  onOpen: (row) => void openSessionRoute(row.session_id, row.project_id),
  onRows: (rows, meta) => void listed(rows, meta),
  emptyHint: () => ($("new-session").hidden ?
    "No sessions on this server yet. Start a session in the zeta TUI; it appears here after Refresh." :
    "No sessions on this server yet. Use New session to start one."),
});
const devices = devicesView();
const work = workspace((reload, method) => {
  sessions.markCurrent(work.viewingSession ? work.id : null);
  updateTitle();
  if (reload && current) {
    void sessions.refresh();
    if (method === "resume") resume.refresh();
  }
}, (reclaiming) => {
  if (!current?.connected) return;
  setConnection(reclaiming ? "Session reconnecting…" : "Connected", reclaiming ? "pending" : "online");
}, inbox.access, children.update, inbox.setProject, (route) => {
  pushNav(route);
}, (frame, session) => {
  const listed = knownSessions.get(frame?.session_id);
  const merged = listed ? {
    ...listed,
    ...session,
    name: session?.name || listed.name,
    first_message_preview: session?.first_message_preview || listed.first_message_preview,
  } : session;
  notify.receive(frame, merged);
});

// The list reads `state_sessions`; residency and ownership come from `list_sessions` rows.
async function listed(rows, {complete, seenIds, startedAt, query}) {
  rememberCatalogRows(rows);
  resume.rerender();
  inbox.rememberSessions(rows);
  const state = current;
  // A search changes only which rows show; residency is re-read on home loads, not on each keystroke.
  if (!state?.connected || query) return;
  let fresh = [];
  const rowsAt = performance.now();
  try {
    const page = await state.rpc.call("list_sessions", {offset: 0, limit: 50});
    if (Array.isArray(page?.sessions)) fresh = page.sessions;
  } catch { /* the selected row is looked up below */ }
  if (state !== current) return;
  const id = work.id;
  if (id && !fresh.some((row) => row?.session_id === id)) {
    const row = await findSessionRow(state, id, knownSessions.get(id)?.project_id);
    if (state !== current) return;
    if (row) fresh.push(row);
  }
  rememberCatalogRows(fresh);
  // A stored-state read can lag a session opened a moment ago: a session that `list_sessions` still
  // returns is present, so its saved reading position and ownership stay.
  const presentIds = complete ? new Set([...seenIds, ...fresh.map((row) => row?.session_id)]) : null;
  work.syncRows(fresh, {presentIds, listed: rows.length > 0, startedAt, rowsAt});
}

// Reads one fresh `list_sessions` row; a project hint narrows the scan to that project's sessions.
async function findSessionRow(state, sessionId, projectId = null) {
  for (const project of projectId ? [projectId, null] : [null]) {
    let offset = 0;
    for (let pageIndex = 0; pageIndex < 20; pageIndex++) {
      if (state !== current || !state.connected) return null;
      let page;
      try {
        page = await state.rpc.call("list_sessions", {offset, limit: 50, ...(project && {project_id: project})});
      } catch {
        break;
      }
      if (state !== current || !Array.isArray(page?.sessions)) return null;
      const row = page.sessions.find((candidate) => candidate?.session_id === sessionId);
      if (row) return row;
      if (page.next_offset === null || !Number.isSafeInteger(page.next_offset) || page.next_offset <= offset) break;
      offset = page.next_offset;
    }
  }
  return null;
}

function applyPanel(route) {
  const closeOthers = (keep) => {
    if (keep !== "children") children.close(false, {fromHistory: true});
    if (keep !== "approvals") work.closeApprovals(null, {fromHistory: true});
  };
  closeOthers(route.panel);
  const opened = route.panel === "approvals" ? work.openApprovals({fromHistory: true}) :
    route.panel === "children" ? children.open({fromHistory: true, childId: route.child}) : false;
  return opened ? route : {...route, panel: null, child: null};
}

function showView(view) {
  app.setView(view);
  updateTitle();
  if (view === "inbox") return inbox.show();
  inbox.hide();
  return true;
}

// Applies a route from a deep link, a nav link, or Back/Forward. Returns the route shown, or null when none was.
async function applyRoute(rawRoute, {replaceOnMissing = false, projectHint = null} = {}) {
  const route = normalizeRoute(rawRoute);
  const seq = ++routeSeq;
  if (!current?.connected) {
    pendingRoute = route;
    navState = route;
    return null;
  }
  navState = route;
  const state = current;
  const stale = () => seq !== routeSeq || current !== state || !state.connected;
  if (route.view === "inbox") {
    children.close(false, {fromHistory: true});
    work.closeApprovals(null, {fromHistory: true});
    if (showView("inbox")) return route;
    showView("sessions");
    pushNav({view: "sessions"}, {replace: true});
    return navState;
  }
  let row = null;
  if (route.session && work.id !== route.session) {
    // A row the last list read returned opens at once; a deep link or an older row reads a fresh one.
    const known = knownSessions.get(route.session);
    row = typeof known?.resident === "boolean" ? known :
      await findSessionRow(state, route.session, projectHint ?? known?.project_id);
    if (stale()) return null;
    if (!row) {
      // The URL and the pane must agree: close the pane and put the home route in place of the bad link.
      children.close(false, {fromHistory: true});
      suppressHistory = true;
      try {
        work.showCatalog({fromHistory: true});
      } finally {
        suppressHistory = false;
      }
      sessions.markCurrent(null);
      showView("sessions");
      pushNav({view: "sessions"}, {replace: true});
      showRouteNotice("The session in this link was not found on this server.");
      updateTitle();
      return null;
    }
  }
  if (route.session) showRouteNotice("");
  // A running session operation ignores select; keep this route pending until it settles, so the URL
  // and the view never disagree for longer than that operation.
  while (work.busy && work.id !== route.session) {
    await work.settled();
    if (stale()) return null;
  }
  showView("sessions");
  suppressHistory = true;
  let shown;
  try {
    if (!route.session) {
      children.close(false, {fromHistory: true});
      work.showCatalog({fromHistory: true});
      sessions.markCurrent(null);
    } else if (work.id === route.session) {
      if (route.panel !== "children") children.close(false, {fromHistory: true});
      if (!work.viewingSession || route.panel !== "children") work.revealSelected();
    } else {
      children.close(false, {fromHistory: true});
      work.select(row, {fromHistory: true});
    }
    shown = applyPanel(route);
  } finally {
    suppressHistory = false;
  }
  if (shown.panel !== route.panel || shown.child !== route.child) pushNav(shown, {replace: true});
  updateTitle();
  return shown;
}

function showRouteNotice(text) {
  $("route-notice-text").textContent = text;
  $("route-notice").hidden = !text;
}

// The tab title names the view: the open session's title, Inbox, or Sessions.
function updateTitle() {
  if (document.body.dataset.refused) return;
  const name = navState.view === "inbox" ? "Inbox" :
    work.viewingSession && navState.session ? $("session-title").textContent.trim() || "Session" : "Sessions";
  // notify.js keeps an unread count in front ("(3) …"); keep it.
  const count = document.title.match(/^\(\d+\)\s+/)?.[0] ?? "";
  document.title = `${count}${name} · zeta`;
}

async function openSessionRoute(sessionId, projectHint = null) {
  if (typeof sessionId !== "string" || !sessionIdPattern.test(sessionId)) return null;
  const shown = await applyRoute({view: "sessions", session: sessionId}, {projectHint});
  if (shown) {
    const hash = buildHash(shown);
    if (location.hash !== hash) {
      history.pushState({zetaNav: true, ...shown}, "", location.pathname + location.search + hash);
    }
  }
  return shown;
}

function setConnection(text, state) {
  $("connection").textContent = text;
  $("connection").dataset.state = state;
  // Phones hide the masthead in a session; the session head carries the same state as a dot.
  $("session-connection").dataset.state = state;
  $("session-connection").title = text;
  $("session-connection").setAttribute("aria-label", text);
}

function renderIdentity(reconnecting = false) {
  if (!signedInAs) {
    $("masthead-signed-in").textContent = "";
    $("identity-login").textContent = "";
    $("masthead-meta").hidden = true;
    app.closeIdentity();
    return;
  }
  $("masthead-signed-in").textContent = reconnecting ? `${signedInAs} · reconnecting` : signedInAs;
  $("identity-login").textContent = signedInAs;
  $("masthead-meta").hidden = false;
}

function focusQuietly(target) {
  if (!target) return;
  target.dataset.programmaticFocus = "true";
  target.addEventListener("blur", () => { delete target.dataset.programmaticFocus; }, {once: true});
  target.focus();
}

// The banner floats over the top of the page, so a short outage never moves the content under it.
function showBanner(message, {severity = "transient", retry = false, attempting = false, countdown = ""} = {}) {
  const banner = $("connection-banner");
  const button = $("reconnect");
  if (!message && !retry) {
    if (document.activeElement === button) {
      focusQuietly($("session-groups").querySelector(".session-select") ?? $("catalog-title"));
    }
    banner.hidden = true;
    delete banner.dataset.severity;
    $("connection-error").textContent = "";
    $("connection-countdown").textContent = "";
    button.hidden = true;
    button.setAttribute("aria-disabled", "false");
    return;
  }
  banner.dataset.severity = severity;
  if ($("connection-error").textContent !== message) $("connection-error").textContent = message;
  $("connection-countdown").textContent = countdown;
  banner.hidden = false;
  button.hidden = !retry;
  button.setAttribute("aria-disabled", String(retry && attempting));
}

function clearRetryTimers() {
  clearTimeout(retryTimer);
  retryTimer = null;
  clearInterval(retryTick);
  retryTick = null;
}

function offline(message = "", {transient = false, retry = false, countdown = ""} = {}) {
  const previous = current;
  current = undefined;
  previous?.rpc.close();
  knownSessions.clear();
  inbox.attach(null);
  resume.attach(null);
  // A short outage keeps the alert controls and recent notices in place; the next hello re-reads them.
  if (!transient) notify.attach(null);
  devices.attach(null);
  work.offline();
  setConnection("Offline", "offline");
  if (transient && signedInAs) renderIdentity(true);
  else if (!signedInAs) renderIdentity(false);
  showBanner(message, {severity: transient ? "transient" : "error", retry, countdown});
  delete document.body.dataset.connected;
  sessions.offline({
    stale: "Offline · showing last loaded sessions (stale).",
    empty: transient ? "Offline · waiting to reconnect." : message ? "Offline." : "Connecting to load sessions.",
  });
}

function hello(role, sessionId, extra = []) {
  // On multi-controller serve, an exact session_id in hello is resident-only.
  return {protocol_version: "1.0", client_version: "1.2", role,
    features: [...new Set([...features, ...extra])],
    ...(sessionId && {session_id: sessionId})};
}

function capabilities(target, result) {
  target.features = Array.isArray(result?.capabilities?.features) ? result.capabilities.features : [];
  target.requests = Array.isArray(result?.capabilities?.requests) ? result.capabilities.requests : [];
  target.instance = result?.instance_id;
  target.readScope = result?.capabilities?.read_scope === "launch" ? "launch" : "home";
}

// The hosted app needs no credential: serve admits this browser by who it is.
function connect({restoring = everConnected} = {}) {
  clearRetryTimers();
  if (current) return;
  const state = {role: "controller"};
  state.open = (onClose, onEvent, sessionId, socketRole = "controller", extra) => {
    const target = {};
    target.rpc = openSocket(() => onClose(target), (frame) => onEvent(frame, target));
    target.ready = target.rpc.ready.then(async () => {
      const result = await target.rpc.call("hello", hello(socketRole, sessionId, extra));
      capabilities(target, result);
      if (socketRole === "controller" && !target.features.includes("multi_controller")) throw new Error("Controller unavailable");
    });
    return target;
  };
  function openCatalog() {
    const rpc = openSocket(() => {
      if (current !== state || state.rpc !== rpc || !state.connected) return;
      state.connected = false;
      inbox.attach(null);
      resume.attach(null);
      setConnection("Reconnecting…", "pending");
      renderIdentity(true);
      sessions.offline({
        stale: "Reconnecting · showing last loaded sessions (stale).",
        empty: "Reconnecting to load sessions…",
      });
      state.rpc = openCatalog();
      void negotiate(state, true);
    });
    return rpc;
  }
  state.rpc = openCatalog();
  current = state;
  void negotiate(state, restoring);
}

function retryLater(message) {
  clearRetryTimers();
  const delays = document.visibilityState === "hidden" ? hiddenRetryDelays : visibleRetryDelays;
  const delay = delays[Math.min(retryCount, delays.length - 1)];
  retryCount++;
  const deadline = Date.now() + delay;
  let shownSeconds = Math.max(1, Math.ceil(delay / 1000));
  const countdownText = (seconds) => ` Retrying in ${seconds} s.`;
  offline(message, {transient: true, retry: true, countdown: countdownText(shownSeconds)});
  retryTick = setInterval(() => {
    const remaining = Math.max(1, Math.ceil((deadline - Date.now()) / 1000));
    if (remaining !== shownSeconds) {
      shownSeconds = remaining;
      $("connection-countdown").textContent = countdownText(remaining);
    }
  }, 250);
  retryTimer = setTimeout(() => connect(), delay);
}

// The socket upgrade hides its HTTP status; the entry page answers with the same admission.
// Returns null (admitted or unreachable), "device_revoked", or "access_limited".
async function refused() {
  try {
    const response = await fetch("/", {cache: "no-store"});
    if (response.status !== 403) return null;
    const page = await response.text();
    return page.includes('data-reason="device_revoked"') ? "device_revoked" : "access_limited";
  } catch {
    return null;
  }
}

function code(text) {
  const element = document.createElement("code");
  element.textContent = text;
  return element;
}

// Same words as the server's refusal page, so a live refusal and a reload show the same card.
function showRefused(reason = "access_limited") {
  clearRetryTimers();
  offline();
  const signedOut = reason === "device_revoked";
  const title = signedOut ? "Signed out" : "Access limited";
  const text = $("refused-text");
  const detail = $("refused-login");
  $("refused-title").textContent = title;
  if (signedOut) {
    const host = location.hostname.split(".")[0] || location.hostname;
    text.replaceChildren("This device was signed out on ", code(host), ". Ask the owner to allow it again.");
    detail.replaceChildren();
  } else {
    text.textContent = "This web app is open only on this Mac and to the allowed tailnet logins.";
    if (signedInKind === "tailnet" && signedInAs) {
      detail.replaceChildren("You are signed in to the tailnet as ", code(signedInAs), ". Ask the owner to add ",
        code(signedInAs), " to ", code("[web] allowed_logins"), " and restart ", code("zeta serve"), ".");
    } else {
      detail.replaceChildren("Open it on this Mac as the user running zeta, or over Tailscale with an allowed tailnet login.");
    }
  }
  $("refused").hidden = false;
  document.body.dataset.refused = "true";
  document.title = `${title} · zeta`;
  $("refused-retry").focus();
}

async function negotiate(state, restoring = false) {
  setConnection(restoring ? "Reconnecting…" : "Connecting…", "pending");
  if (restoring && signedInAs) renderIdentity(true);
  // Keep Retry now visible and aria-disabled during the attempt so keyboard focus never drops to <body>.
  if (!$("connection-banner").hidden) {
    showBanner(restoring ? "Reconnecting…" : "Connecting…", {
      severity: "transient", retry: !$("reconnect").hidden, attempting: true,
    });
  }
  let stage = "upgrade";
  try {
    await state.rpc.ready;
    if (current !== state) return;
    stage = "hello";
    setConnection("Negotiating…", "pending");
    const result = await state.rpc.call("hello", hello("controller"));
    if (current !== state) return;
    capabilities(state, result);
    const {features: accepted, requests} = state;
    if (!accepted.includes("list_sessions_paging") || !requests.includes("list_sessions") ||
        !accepted.includes("multi_controller") || !accepted.includes("state_sessions_query_v1") ||
        !accepted.includes("state_session_groups_v1")) {
      offline("This server did not negotiate the required capabilities. Update zeta and reload.");
      return;
    }
    state.connected = true;
    everConnected = true;
    retryCount = 0;
    document.body.dataset.connected = "true";
    work.attach(state);
    inbox.attach({rpc: state.rpc, requests: state.requests, features: state.features, role: "controller"});
    app.offer("inbox", inbox.available);
    notify.attach({features: state.features});
    devices.attach(state);
    setConnection("Connected", "online");
    const identity = result?.web_identity;
    signedInKind = identity?.kind === "tailnet" && typeof identity.login === "string" ? "tailnet" : "local";
    signedInAs = signedInKind === "tailnet" ? identity.login : "This Mac";
    renderIdentity(false);
    showBanner("");
    await sessions.attach(state);
    if (state === current) resume.attach(state);
    if (!restoring && state === current) {
      let openedDeepLink = false;
      if (pendingRoute) {
        const target = pendingRoute;
        pendingRoute = null;
        const shown = await applyRoute(target, {replaceOnMissing: true});
        if (shown && state === current && (shown.session || shown.view !== "sessions")) {
          // The link is the first entry of this tab: put the sessions home under it, so Back stays in the app.
          const base = location.pathname + location.search;
          history.replaceState({zetaNav: true, ...normalizeRoute(null)}, "", base);
          history.pushState({zetaNav: true, ...shown}, "", base + buildHash(shown));
          openedDeepLink = true;
        }
      }
      if (!openedDeepLink && state === current && document.activeElement === document.body) {
        focusQuietly($("catalog-title"));
      }
    } else if (restoring && state === current && navState.view === "inbox") {
      showView("inbox");
    }
  } catch (error) {
    if (current !== state) return;
    const refusal = stage === "upgrade" ? await refused() : null;
    if (refusal) {
      if (current === state) showRefused(refusal);
      return;
    }
    if (current !== state) return;
    retryLater(
      stage === "upgrade" ? "Could not reach zeta serve." :
      error.code === -32001 ? "No controller slot is free on this server." :
      "Could not negotiate a connection.",
    );
  }
}

function retryNow() {
  if (current || document.body.dataset.refused || !retryTimer) return;
  retryCount = 0;
  connect();
}

$("masthead-endpoint").textContent = location.host;
$("reconnect").addEventListener("click", () => {
  if (current || $("reconnect").getAttribute("aria-disabled") === "true") return;
  retryCount = 0;
  connect();
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") retryNow();
});
window.addEventListener("online", retryNow);
window.addEventListener("focus", retryNow);
$("refresh").addEventListener("click", () => { if (current?.connected) resume.refresh(); });
$("refused-retry").addEventListener("click", () => location.reload());
$("skip").addEventListener("click", (event) => {
  event.preventDefault();
  const target = navState.view === "inbox" ? $("inbox-panel-title") :
    work.viewingSession ? $("session-title") : $("catalog-title");
  target.focus();
});
window.addEventListener("zeta-device-revoked", () => {
  if (document.body.dataset.refused) return;
  showRefused("device_revoked");
});
// Nav links change only the hash; keep each entry's route in history state like pushNav does.
$("app-nav").addEventListener("click", (event) => {
  const link = event.target.closest(".nav-item");
  if (!link || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  const route = normalizeRoute({view: link.dataset.view});
  if (sameRoute(route, navState)) return;
  pushNav(route);
  void applyRoute(route);
});
history.replaceState({zetaNav: true, ...navState}, "", location.pathname + location.search + buildHash(navState));
app.setView(navState.view);
window.addEventListener("popstate", (event) => {
  const route = event.state?.zetaNav ? event.state : parseHash(location.hash);
  // An edited hash that names no valid view or session is rewritten to the route it shows.
  if (!event.state?.zetaNav) {
    history.replaceState({zetaNav: true, ...route}, "", location.pathname + location.search + buildHash(route));
  }
  void applyRoute(route);
});
$("route-notice-dismiss").addEventListener("click", () => {
  showRouteNotice("");
  $("catalog-title").focus();
});
new MutationObserver(updateTitle).observe($("session-title"), {childList: true, characterData: true, subtree: true});
// Desktop: Escape in an open session returns to the list (a dialog, panel, or field keeps its own Escape).
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || event.defaultPrevented || !navState.session || navState.panel) return;
  if (window.matchMedia("(max-width: 44rem)").matches || document.querySelector("dialog[open]")) return;
  if (event.target.closest?.("input, textarea, select, [contenteditable], .identity-panel")) return;
  if (!$("identity-panel").hidden) return;
  event.preventDefault();
  pushNav({view: "sessions"});
  void applyRoute({view: "sessions"});
});
window.addEventListener("pagehide", () => {
  clearRetryTimers();
  offline();
});
window.addEventListener("pageshow", (event) => {
  if (event.persisted && !current && !document.body.dataset.refused) connect();
});
connect();

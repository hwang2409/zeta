import {openSocket} from "./rpc.js";
import {cwdBasename, sessionTitle} from "./transcript.js";
import {workspace, workFeatures} from "./workspace.js";
import {inboxView, inboxFeatures} from "./inbox.js";
import {resumeView, resumeFeatures} from "./resume.js";
import {childrenView} from "./children.js";
import {notifyView, notifyFeatures} from "./notify.js";
import {devicesView, devicesFeatures} from "./devices.js";
import {pushView, pushFeatures} from "./push.js";

const $ = (id) => document.getElementById(id);
const features = ["web_identity_v1", "multi_controller", "list_sessions_paging", "serve_observers", "session_in_scope", "projects", "child_runs", ...workFeatures, ...inboxFeatures, ...resumeFeatures, ...notifyFeatures, ...devicesFeatures, ...pushFeatures];
const dateFormat = new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeStyle: "short"});
const pageSize = 20;
const sessionIdPattern = /^[a-f0-9]{32}$/;
const validPanels = new Set(["approvals", "children", "inbox"]);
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

function normalizeRoute(route) {
  const session = typeof route?.session === "string" && sessionIdPattern.test(route.session) ? route.session : null;
  const rawChild = typeof route?.child === "string" ? route.child : "";
  const child = session && rawChild ? rawChild : null;
  const rawPanel = typeof route?.panel === "string" ? route.panel : "";
  const panel = validPanels.has(rawPanel) ? rawPanel : (child ? "children" : null);
  const validPanel = (panel === "approvals" || panel === "children") && !session ? null : panel;
  return {session, panel: validPanel, child: validPanel === "children" ? child : null};
}

function parseHash(hash) {
  const raw = typeof hash === "string" && hash.startsWith("#") ? hash.slice(1) : "";
  if (!raw) return {session: null, panel: null, child: null};
  const params = new URLSearchParams(raw);
  return normalizeRoute({session: params.get("session"), panel: params.get("panel"), child: params.get("child")});
}

function buildHash(route) {
  const params = new URLSearchParams();
  if (route.session) params.set("session", route.session);
  if (route.panel) params.set("panel", route.panel);
  if (route.session && route.panel === "children" && route.child) params.set("child", route.child);
  const text = params.toString();
  return text ? `#${text}` : "";
}

let navState = parseHash(location.hash);
let pendingRoute = (navState.session || navState.panel) ? {...navState} : null;
let suppressHistory = false;
let routeSeq = 0;

function pushNav(next, {replace = false} = {}) {
  const normalized = normalizeRoute(next);
  if (suppressHistory && !replace) {
    navState = normalized;
    return;
  }
  if (normalized.session === navState.session &&
      normalized.panel === navState.panel &&
      normalized.child === navState.child) return;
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
      knownSessions.set(row.session_id, row);
    }
  }
}

const inbox = inboxView((panel) => {
  pushNav({session: work.viewingSession ? work.id : null, panel, child: null});
});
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
  (sessionId) => Boolean(work.viewingSession && work.id === sessionId && !children.isOpen()),
);
const devices = devicesView();
const push = pushView();
const work = workspace((reload, method) => {
  for (const button of $("rows").querySelectorAll(".session-select")) {
    button.setAttribute("aria-current", String(button.dataset.session === work.id));
  }
  if (reload && current) {
    void loadSessions(current, [0]);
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

async function findSessionRow(state, sessionId) {
  // Always read fresh rows: a cached row can carry a stale resident flag into select.
  let offset = 0;
  for (let pageIndex = 0; pageIndex < 20; pageIndex++) {
    if (state !== current || !state.connected) return null;
    try {
      const page = await state.rpc.call("list_sessions", {offset, limit: 50});
      if (state !== current || !Array.isArray(page?.sessions)) return null;
      const row = page.sessions.find((candidate) => candidate?.session_id === sessionId);
      if (row) return row;
      if (page.next_offset === null || !Number.isSafeInteger(page.next_offset) || page.next_offset <= offset) break;
      offset = page.next_offset;
    } catch {
      return null;
    }
  }
  return null;
}

function applyPanel(route) {
  const closeOthers = (keep) => {
    if (keep !== "children") children.close(false, {fromHistory: true});
    if (keep !== "approvals") work.closeApprovals(null, {fromHistory: true});
    if (keep !== "inbox") inbox.closePanel(false, {fromHistory: true, closeDetails: true});
  };
  closeOthers(route.panel);
  const opened = route.panel === "approvals" ? work.openApprovals({fromHistory: true}) :
    route.panel === "inbox" ? inbox.openPanel({fromHistory: true}) :
    route.panel === "children" ? children.open({fromHistory: true, childId: route.child}) : false;
  return opened ? route : {...route, panel: null, child: null};
}

// Applies a route from a deep link or Back/Forward. Returns the route shown, or null when none was.
async function applyRoute(rawRoute, {replaceOnMissing = false} = {}) {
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
  let row = null;
  if (route.session && work.id !== route.session) {
    row = await findSessionRow(state, route.session);
    if (stale()) return null;
    if (!row) {
      $("list-status").textContent = "Session from link was not found on this server.";
      if (replaceOnMissing) pushNav({session: null, panel: null, child: null}, {replace: true});
      return null;
    }
  }
  // A running session operation ignores select; keep this route pending until it settles, so the URL
  // and the view never disagree for longer than that operation.
  while (work.busy && work.id !== route.session) {
    await work.settled();
    if (stale()) return null;
  }
  suppressHistory = true;
  let shown;
  try {
    if (!route.session) {
      children.close(false, {fromHistory: true});
      work.showCatalog({fromHistory: true});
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
  return shown;
}

async function openSessionRoute(sessionId) {
  if (typeof sessionId !== "string" || !sessionIdPattern.test(sessionId)) return null;
  const shown = await applyRoute({session: sessionId, panel: null, child: null});
  if (shown) {
    const hash = buildHash(shown);
    if (location.hash !== hash) {
      history.pushState({zetaNav: true, ...shown}, "", location.pathname + location.search + hash);
    }
  }
  return shown;
}

function node(tag, content, className) {
  const element = document.createElement(tag);
  element.textContent = content;
  if (className) element.className = className;
  return element;
}

function sessionRow(row) {
  const item = node("li", "", "session");
  const head = node("div", "", "row-head");
  const title = sessionTitle(row);
  const select = node("button", title, "session-select");
  select.type = "button";
  select.title = title;
  select.dataset.session = row.session_id;
  select.setAttribute("aria-current", String(row.session_id === work.id));
  select.onclick = () => { if (!work.busy) children.close(false, {fromHistory: true}); work.select(row); };
  head.append(select);
  const holding = row.resident === true ? "Resident here" :
    row.in_use === true ? "Other process" : row.in_use === false ? "Stored" : "Ownership unknown";
  const tags = node("div", "", "tags");
  const owner = row.in_use && row.owner_pid ? `${holding} · PID ${row.owner_pid}` : holding;
  tags.append(node("span", owner, row.resident ? "tag resident" : "tag"));
  if (row.in_scope === false) {
    const scope = node("span", "Outside scope", "tag scope");
    scope.title = "This server cannot open sessions from other projects";
    tags.append(scope);
  }
  if (row.in_scope === null) tags.append(node("span", "Scope unknown", "tag"));
  head.append(tags);
  item.append(head);
  const hasName = typeof row.name === "string" && row.name.trim().length > 0;
  const previewText = typeof row.first_message_preview === "string"
    ? row.first_message_preview.replace(/\s+/g, " ").trim()
    : "";
  if (hasName && previewText) {
    const preview = node("p", previewText, "preview");
    preview.title = previewText;
    item.append(preview);
  }
  const meta = node("div", "", "meta");
  const cwdBase = cwdBasename(row.cwd);
  if (cwdBase) {
    const cwdNode = node("span", cwdBase, "cwd-short");
    cwdNode.title = row.cwd;
    meta.append(cwdNode);
  }
  const modelText = [row.provider, row.model].filter(Boolean).join(" / ");
  if (modelText) meta.append(node("span", modelText));
  const updated = new Date(row.updated_at);
  if (Number.isFinite(updated.valueOf())) {
    const time = node("time", dateFormat.format(updated));
    time.dateTime = updated.toISOString();
    meta.append(time);
  }
  if (row.session_id) {
    const shortId = node("code", row.session_id.slice(0, 8), "session-id");
    shortId.title = row.session_id;
    meta.append(shortId);
  }
  item.append(meta);
  return item;
}

function matchesFilter(row, query) {
  if (!query) return true;
  return [sessionTitle(row), row.name, row.first_message_preview, row.cwd]
    .some((value) => typeof value === "string" && value.toLowerCase().includes(query));
}

function renderLoadedRows(state) {
  const sessions = state.pageSessions ?? [];
  const offset = state.pageOffset ?? 0;
  const project = state.project ?? "";
  const rawQuery = $("session-filter").value.trim();
  const query = rawQuery.toLowerCase();
  const filtered = query ? sessions.filter((row) => matchesFilter(row, query)) : sessions;
  $("rows").replaceChildren(...filtered.map(sessionRow));
  $("rows").hidden = !filtered.length;
  $("scope-legend").hidden = !filtered.some((row) => row.in_scope === false);
  if (!sessions.length) {
    $("list-status").textContent = offset ? "No sessions on this page. Go back or refresh." :
      project ? "No sessions in this project." :
        $("new-session").hidden ? "No sessions on this server yet. Start a session in the zeta TUI; it appears here after Refresh." :
          "No sessions on this server yet. Use New session to start one.";
  } else if (query) {
    $("list-status").textContent = filtered.length ?
      `Showing ${filtered.length} of ${sessions.length} loaded (${offset + 1}–${offset + sessions.length})${state.next !== null ? " · more available" : ""}` :
      `No loaded sessions match “${rawQuery}”.`;
  } else {
    $("list-status").textContent = `Showing ${offset + 1}–${offset + sessions.length}${state.next !== null ? " · more available" : ""}`;
  }
}

function setConnection(text, state) {
  $("connection").textContent = text;
  $("connection").dataset.state = state;
}

function renderIdentity(reconnecting = false) {
  if (!signedInAs) {
    $("masthead-signed-in").textContent = "";
    $("masthead-signed-in").removeAttribute("title");
    $("masthead-meta").hidden = true;
    return;
  }
  $("masthead-signed-in").textContent = reconnecting ? `${signedInAs} · reconnecting` : signedInAs;
  $("masthead-signed-in").title = signedInAs;
  $("masthead-meta").hidden = false;
}

function focusQuietly(target) {
  if (!target) return;
  target.dataset.programmaticFocus = "true";
  target.addEventListener("blur", () => { delete target.dataset.programmaticFocus; }, {once: true});
  target.focus();
}

function showBanner(message, {severity = "transient", retry = false, attempting = false} = {}) {
  const banner = $("connection-banner");
  const button = $("reconnect");
  if (!message && !retry) {
    if (document.activeElement === button) {
      focusQuietly($("rows").querySelector(".session-select") ?? $("catalog-title"));
    }
    banner.hidden = true;
    delete banner.dataset.severity;
    $("connection-error").textContent = "";
    button.hidden = true;
    button.setAttribute("aria-disabled", "false");
    return;
  }
  banner.dataset.severity = severity;
  $("connection-error").textContent = message;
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

function offline(message = "", keepRows = false, {transient = false, retry = false} = {}) {
  const previous = current;
  current = undefined;
  previous?.rpc.close();
  knownSessions.clear();
  inbox.attach(null);
  resume.attach(null);
  notify.attach(null);
  devices.attach(null);
  push.attach(null);
  work.offline();
  setConnection("Offline", "offline");
  if (transient && signedInAs) renderIdentity(true);
  else if (!signedInAs) renderIdentity(false);
  showBanner(message, {severity: transient ? "transient" : "error", retry});
  delete document.body.dataset.connected;
  $("refresh").disabled = true;
  hideRetry();
  $("catalog-filters").hidden = true;
  $("projects").hidden = true;
  $("session-filter").value = "";
  $("project-status").textContent = "";
  $("project").replaceChildren(new Option("All projects", ""));
  $("project").removeAttribute("aria-disabled");
  $("pagination").hidden = true;
  $("rows").removeAttribute("aria-busy");
  if (keepRows && $("rows").childElementCount) {
    $("rows").dataset.stale = "true";
    $("list-status").textContent = "Offline · showing last loaded sessions (stale).";
  } else {
    delete $("rows").dataset.stale;
    $("rows").replaceChildren();
    $("rows").hidden = true;
    $("scope-legend").hidden = true;
    $("list-status").textContent = transient ? "Offline · waiting to reconnect." :
      message ? "Offline." : "Connecting to load sessions.";
  }
}

function hidePagination() {
  if ($("pagination").contains(document.activeElement)) $("refresh").focus();
  $("pagination").hidden = true;
}

function hideRetry() {
  if (document.activeElement === $("list-retry")) $("refresh").focus();
  $("list-retry").hidden = true;
}

function catalogControls(state) {
  $("refresh").setAttribute("aria-disabled", state.loading);
  $("previous").setAttribute("aria-disabled", state.loading || state.offsets.length < 2);
  $("next").setAttribute("aria-disabled", state.loading || state.next === null);
  $("project").setAttribute("aria-disabled", state.loading);
}

async function loadSessions(state, offsets, {scrollTop = false} = {}) {
  const seq = (state.loadSeq ?? 0) + 1;
  state.loadSeq = seq;
  state.loading = true;
  const offset = offsets.at(-1);
  const project = $("project").value;
  hideRetry();
  catalogControls(state);
  $("list-status").textContent = "Loading sessions…";
  if ($("rows").childElementCount) $("rows").setAttribute("aria-busy", "true");
  try {
    const params = {offset, limit: pageSize};
    if (project) params.project_id = project;
    const page = await state.rpc.call("list_sessions", params);
    if (state !== current || seq !== state.loadSeq) return;
    if (!Array.isArray(page?.sessions) || !(page.next_offset === null ||
        (Number.isSafeInteger(page.next_offset) && page.next_offset > offset))) {
      throw new Error("Invalid catalog page");
    }
    state.project = project;
    state.offsets = offsets;
    state.failedOffsets = null;
    state.next = page.next_offset;
    state.pageSessions = page.sessions;
    state.pageOffset = offset;
    rememberCatalogRows(page.sessions);
    resume.rerender();
    inbox.rememberSessions(page.sessions);
    delete $("rows").dataset.stale;
    state.loading = false;
    $("rows").removeAttribute("aria-busy");
    renderLoadedRows(state);
    if (state.offsets.length < 2 && state.next === null) hidePagination();
    else $("pagination").hidden = false;
    catalogControls(state);
    if (project) {
      state.seenIds = null;
    } else if (offset === 0) {
      state.seenIds = new Set(page.sessions.map((row) => row.session_id));
    } else if (state.seenIds) {
      for (const row of page.sessions) state.seenIds.add(row.session_id);
    }
    const presentIds = !project && state.next === null && state.seenIds ? state.seenIds : null;
    work.syncRows(page.sessions, {presentIds});
    if (scrollTop) $("list-status").scrollIntoView({block: "nearest"});
  } catch {
    if (state !== current || seq !== state.loadSeq) return;
    state.failedOffsets = offsets;
    if ($("rows").childElementCount) {
      $("rows").dataset.stale = "true";
      $("list-status").textContent = "Could not load sessions · showing last loaded sessions (stale).";
    } else {
      state.pageSessions = [];
      delete $("rows").dataset.stale;
      $("rows").replaceChildren();
      $("rows").hidden = true;
      $("scope-legend").hidden = true;
      hidePagination();
      $("list-status").textContent = "Could not load sessions. Refresh or retry to try again.";
    }
    $("list-retry").hidden = false;
  } finally {
    if (state === current && seq === state.loadSeq) {
      state.loading = false;
      $("rows").removeAttribute("aria-busy");
      catalogControls(state);
    }
  }
}

async function loadProjects(state) {
  const more = $("more-projects");
  if (state.projectsLoading || state.projectOffset === null) return;
  state.projectsLoading = true;
  more.setAttribute("aria-disabled", "true");
  $("project-status").textContent = "Loading projects…";
  try {
    const page = await state.rpc.call("list_projects", {offset: state.projectOffset, limit: 50});
    if (state !== current) return;
    state.projectOffset = page.next_offset;
    for (const project of page.projects) $("project").add(new Option(project.name, project.id));
    $("projects").hidden = $("project").options.length < 2;
    if (page.next_offset === null && document.activeElement === more) $("project").focus();
    more.hidden = page.next_offset === null;
    $("project-status").textContent = "";
  } catch {
    if (state !== current) return;
    $("projects").hidden = false;
    more.hidden = false;
    $("project-status").textContent = "Could not load projects. Use More projects to retry.";
  } finally {
    state.projectsLoading = false;
    if (state === current) more.setAttribute("aria-disabled", "false");
  }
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
}

// The hosted app needs no credential: serve admits this browser by who it is.
function connect({restoring = everConnected} = {}) {
  clearRetryTimers();
  if (current) return;
  const state = {offsets: [0], next: null, projectOffset: 0, project: "", role: "controller"};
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
      $("refresh").disabled = true;
      if ($("rows").childElementCount) {
        $("rows").dataset.stale = "true";
        $("list-status").textContent = "Reconnecting · showing last loaded sessions (stale).";
      } else {
        $("list-status").textContent = "Reconnecting to load sessions…";
      }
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
  const countdownText = (seconds) => `${message} Retrying in ${seconds} s.`;
  offline(countdownText(shownSeconds), everConnected, {transient: true, retry: true});
  retryTick = setInterval(() => {
    const remaining = Math.max(1, Math.ceil((deadline - Date.now()) / 1000));
    if (remaining !== shownSeconds) {
      shownSeconds = remaining;
      $("connection-error").textContent = countdownText(remaining);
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

function showRefused(reason = "access_limited") {
  clearRetryTimers();
  offline();
  const signedOut = reason === "device_revoked";
  const host = location.hostname.split(".")[0] || location.hostname;
  $("refused-title").textContent = signedOut ? "Signed out" : "Access limited";
  $("refused-text").textContent = signedOut ?
    `This device was signed out on ${host}. Ask the owner to allow it again.` :
    "This web app is open only on this Mac and to the allowed tailnet logins.";
  if (signedOut) {
    $("refused-login").textContent = signedInAs ? `Last signed in as ${signedInAs}.` : "";
  } else if (signedInKind === "tailnet" && signedInAs) {
    $("refused-login").textContent =
      `Last signed in as ${signedInAs}. Ask the owner to add ${signedInAs} to [web] allowed_logins and restart zeta serve.`;
  } else {
    $("refused-login").textContent = signedInAs ? `Last signed in as ${signedInAs}.` : "";
  }
  $("refused").hidden = false;
  document.body.dataset.refused = "true";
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
  if ($("rows").dataset.stale) $("list-status").textContent = "Reconnecting · showing last loaded sessions (stale).";
  else $("list-status").textContent = restoring ? "Reconnecting to load sessions…" : "Connecting to load sessions.";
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
        !accepted.includes("multi_controller")) {
      offline("This server did not negotiate the required capabilities. Update zeta and reload.");
      return;
    }
    state.connected = true;
    everConnected = true;
    retryCount = 0;
    document.body.dataset.connected = "true";
    work.attach(state);
    inbox.attach({rpc: state.rpc, requests: state.requests, features: state.features, role: "controller"});
    notify.attach({features: state.features});
    devices.attach(state);
    push.attach(state);
    setConnection("Connected", "online");
    const identity = result?.web_identity;
    signedInKind = identity?.kind === "tailnet" && typeof identity.login === "string" ? "tailnet" : "local";
    signedInAs = signedInKind === "tailnet" ? identity.login : "This Mac";
    renderIdentity(false);
    showBanner("");
    $("refresh").disabled = false;
    $("catalog-filters").hidden = false;
    await loadSessions(state, [0]);
    if (state === current) resume.attach(state);
    if (!restoring && state === current) {
      let openedDeepLink = false;
      if (pendingRoute) {
        const target = pendingRoute;
        pendingRoute = null;
        const shown = await applyRoute(target, {replaceOnMissing: true});
        if (shown && state === current && (shown.session || shown.panel)) {
          // The link is the first entry of this tab: put the catalog under it, so Back stays in the app.
          const base = location.pathname + location.search;
          history.replaceState({zetaNav: true, session: null, panel: null, child: null}, "", base);
          history.pushState({zetaNav: true, ...shown}, "", base + buildHash(shown));
          openedDeepLink = Boolean(shown.session);
        }
      }
      if (!openedDeepLink && state === current && document.activeElement === document.body) {
        focusQuietly($("rows").querySelector(".session-select") ?? $("catalog-title"));
      }
    }
    // A fresh state has not listed projects yet; a socket reopened on the same state keeps its list.
    if (state === current && state.projectOffset === 0 && requests.includes("list_projects")) {
      loadProjects(state);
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
$("masthead-endpoint").title = location.host;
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
$("refused-retry").addEventListener("click", () => location.reload());
window.addEventListener("zeta-device-revoked", () => {
  if (document.body.dataset.refused) return;
  showRefused("device_revoked");
});
$("session-filter").addEventListener("input", () => {
  if (current && !current.loading) renderLoadedRows(current);
});
$("refresh").addEventListener("click", () => { if (current) { loadSessions(current, [0]); resume.refresh(); } });
$("list-retry").addEventListener("click", () => { if (current) loadSessions(current, current.failedOffsets ?? current.offsets); });
$("project").addEventListener("change", () => {
  if (!current) return;
  loadSessions(current, [0]);
});
$("more-projects").addEventListener("click", () => { if (current) loadProjects(current); });
$("previous").addEventListener("click", () => {
  if (current?.offsets.length > 1) loadSessions(current, current.offsets.slice(0, -1), {scrollTop: true});
});
$("next").addEventListener("click", () => {
  if (current && current.next !== null) loadSessions(current, [...current.offsets, current.next], {scrollTop: true});
});
history.replaceState({zetaNav: true, ...navState}, "", location.pathname + location.search + buildHash(navState));
window.addEventListener("popstate", (event) => {
  const route = event.state?.zetaNav ? event.state : parseHash(location.hash);
  void applyRoute(route);
});
window.addEventListener("pagehide", () => {
  clearRetryTimers();
  offline();
});
window.addEventListener("pageshow", (event) => {
  if (event.persisted && !current && !document.body.dataset.refused) connect();
});
connect();

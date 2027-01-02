import {projection, rememberToolName, replay, staticSettleState} from "./replay.js";
import {$, phoneMedia, sessionTitle, transcriptView} from "./transcript.js";
import {deliveries} from "./delivery.js";
import {approvalView} from "./approvals.js";

export const workFeatures = ["session_replay_seq", "in_flight_replay", "session_history_read_v1",
  "session_history_fidelity", "shared_session_interaction", "assistant_reset", "approval_reconnect", "turn_reconnect",
  "approval_history", "served_turn_end", "delivery_id", "delivery_session_guard", "user_message_delivery_id"];

const joinMethod = "session_history_and_subscribe";
const sharedMethod = "session_interaction_join";
const resident = (s) => s.row.resident === true;
const ownedKey = "zeta.web.owned";
const maxOwned = 64;
// Streamed text repaints at most this often; every other event still repaints at once.
const deltaPaintMs = 125;
// The session ids this tab owned on one server instance (ids only, never a token). sessionStorage keeps
// them across a reload of the same tab; another tab or a link opened elsewhere starts empty.
function ownedStore() {
  const ids = new Set();
  let instance;
  const save = () => {
    try {
      if (!instance || !ids.size) sessionStorage.removeItem(ownedKey);
      else sessionStorage.setItem(ownedKey, JSON.stringify({instance, ids: [...ids]}));
    } catch { /* Storage is optional; ownership then lasts for this page only. */ }
  };
  return {
    has: (id) => ids.has(id),
    add(id) {
      if (!id || ids.has(id)) return;
      ids.add(id);
      while (ids.size > maxOwned) ids.delete(ids.values().next().value);
      save();
    },
    delete(id) { if (ids.delete(id)) save(); },
    attach(next) {
      if (!next || next === instance) return;
      instance = next;
      ids.clear();
      try {
        const saved = JSON.parse(sessionStorage.getItem(ownedKey) ?? "null");
        if (saved?.instance === next && Array.isArray(saved.ids)) {
          for (const id of saved.ids.slice(-maxOwned)) if (typeof id === "string" && /^[0-9a-f]{32}$/.test(id)) ids.add(id);
        }
      } catch { /* A damaged entry reads as no owned sessions. */ }
      save();
    },
  };
}
const stored = (s) => s.row.in_scope === true && !resident(s);
const endsHistoryGroup = (row) => Boolean(row && (
  row.role === "user" || row.role === "assistant" || row.role === "tool" ||
  row.notification || row.transcript_recovery || row.event === "turn_start" ||
  (row.role === "system" && !row.event && Array.isArray(row.content))
));
const has = (link, method, ...features) => link?.requests.includes(method) &&
  features.every((name) => link.features.includes(name));
const hasFeature = (link, name) => Boolean(link?.features?.includes(name));
const canReplay = (link) => has(link, joinMethod, "session_replay_seq", "in_flight_replay");
const reclaimable = (link) => link?.features.includes("approval_reconnect") && link.features.includes("turn_reconnect");
const ownerConnected = (error) => error?.code === -32014 ||
  (error?.code === -32003 && error?.reason === "session_mismatch");
const failed = (error) => {
  if (error?.reason === "session_mismatch") {
    return "This live session has no connected owner right now. Reclaim session to take control, or refresh the list.";
  }
  return ({
    [-32014]: "Another tab or device now controls this session.",
    [-32003]: "This session is no longer live. Refresh the session list to reopen it.",
    [-32004]: "This session is busy or already owned. Wait, then try the action again.",
    [-32005]: "Serve could not open the session. Check its provider setup and storage on the host.",
    [-32009]: "The transcript changed during the read. Reload the transcript to start again.",
  }[error.code] ?? "The operation could not be confirmed. Reload the transcript or refresh the session list.");
};

const setupReasons = {
  provider_missing: "No provider is set up on this server. Log in to a provider on the host, or start with a provider that needs no login.",
  login_required: "The provider account needs a new login on the host.",
  account_default_missing: "This provider has accounts but no default account. Choose a default account on the host.",
  account_unavailable: "The selected provider account cannot be used now. Log in again or choose another account on the host.",
  account_registry_conflict: "The account registry on the host has conflicting entries. Repair it on the host, then retry.",
  account_registry_corrupt: "The account registry on the host cannot be read. Repair it on the host, then retry.",
};
// The protocol defines serve steps for the `provider` parameter only; any other form shows as text.
const serveRecovery = /^new_session\.provider=([A-Za-z0-9._:-]{1,64})$/;
const maxRecoveries = 20; // the schema's maxItems for `recoveries`
function setupNode(tag, text = "", className = "") {
  const el = document.createElement(tag);
  if (text) el.textContent = text;
  if (className) el.className = className;
  return el;
}
// One recovery step: a `serve` provider step retries New session with that provider; any other step
// is a command with Copy. Returns null for a step without a command.
function setupStep(step, retry, status) {
  const command = typeof step?.command === "string" ? step.command.slice(0, 512) : "";
  if (!command) return null;
  const row = setupNode("div", "", "setup-step");
  const provider = step.surface === "serve" ? serveRecovery.exec(command)?.[1] : undefined;
  if (provider) {
    const button = setupNode("button", `Start with ${provider}`);
    button.type = "button";
    button.onclick = () => retry({provider});
    row.append(button);
    return row;
  }
  const code = setupNode("code", command, "setup-command");
  const copy = setupNode("button", "Copy");
  copy.type = "button";
  copy.setAttribute("aria-label", `Copy ${command}`);
  copy.onclick = () => copyCommand(code, command, status);
  row.append(setupNode("span", step.surface === "cli" ? "Run on the host:" : "Use:", "help"), code, copy);
  return row;
}
// Renders `setup_required` error data (docs/serve-protocol.md, new_session errors).
function renderSetup(card, data, retry) {
  const title = setupNode("h2", "Set up a provider to start a session");
  title.id = "setup-title";
  title.tabIndex = -1;
  const reason = typeof data?.reason === "string" ? data.reason : "";
  const parts = [title, setupNode("p", setupReasons[reason] ?? "Session setup is needed on the host before a session can start.", "help")];
  if (typeof data?.action === "string" && data.action) parts.push(setupNode("p", data.action.slice(0, 512), "help"));
  const status = setupNode("p", "", "help");
  status.setAttribute("role", "status");
  const all = Array.isArray(data?.recoveries) ? data.recoveries.filter(Array.isArray) : [];
  const list = setupNode("ol", "", "setup-recoveries");
  list.setAttribute("aria-label", "Setup options");
  for (const steps of all.slice(0, maxRecoveries)) {
    const rows = steps.slice(0, 3).map((step) => setupStep(step, retry, status)).filter(Boolean);
    if (!rows.length) continue;
    const item = setupNode("li", "", "setup-recovery");
    item.append(...rows);
    list.append(item);
  }
  if (list.childElementCount) parts.push(list);
  if (all.length > maxRecoveries || data?.recoveries_truncated === true) {
    parts.push(setupNode("p", "The server has more setup options than it listed.", "help"));
  }
  const actions = setupNode("div", "", "actions");
  const again = setupNode("button", "Retry");
  again.type = "button";
  again.onclick = () => retry();
  actions.append(again);
  if (list.querySelector(".setup-command")) actions.append(setupNode("span", "Run a command on the host, then Retry.", "help"));
  parts.push(actions, status);
  card.replaceChildren(...parts);
  card.hidden = false;
}
function copyCommand(code, command, status) {
  const select = () => {
    const range = document.createRange();
    range.selectNodeContents(code);
    getSelection()?.removeAllRanges();
    getSelection()?.addRange(range);
  };
  if (!navigator.clipboard?.writeText) {
    select();
    status.textContent = "Command selected. Copy it with your keyboard.";
    return;
  }
  navigator.clipboard.writeText(command).then(
    () => { status.textContent = "Command copied."; },
    () => { select(); status.textContent = "Could not copy. The command is selected; copy it with your keyboard."; },
  );
}

export function workspace(catalogChanged, sessionLinkChanged, accessChanged, childrenChanged, projectChanged, navChanged, onNotice = null) {
  const view = transcriptView((text) => {
    const s = selected;
    if (!s?.session_id || !controller()) return;
    if (delivery.copyToDraft(s.session_id, text)) {
      s.draft = delivery.draft(s.session_id);
      paint();
      if (!$("composer").hidden && !$("draft").disabled) $("draft").focus();
    }
  }, () => triggerOlder(false));
  const delivery = deliveries(paint);
  const readingPositions = new Map();
  const sessionToolNames = new Map();
  const owned = ownedStore();
  const maxSavedPositions = 32;
  const phoneQuery = window.matchMedia?.(phoneMedia);
  const isPhoneLayout = () => Boolean(phoneQuery?.matches);
  const supportsFieldSizing = typeof CSS !== "undefined" && CSS.supports?.("field-sizing", "content");
  function syncDraftHeight() {
    const el = $("draft");
    if (!el) return;
    if (!isPhoneLayout() || supportsFieldSizing) {
      el.style.height = "";
      return;
    }
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight + (el.offsetHeight - el.clientHeight)}px`;
  }
  phoneQuery?.addEventListener("change", () => { syncDraftHeight(); paint(); });
  for (const id of ["open-approvals", "open-children"]) {
    $(id)?.addEventListener("click", () => saveReading(selected), true);
  }
  function getToolNames(id) {
    if (!id) return null;
    if (!sessionToolNames.has(id)) {
      sessionToolNames.set(id, new Map());
      while (sessionToolNames.size > maxSavedPositions) {
        sessionToolNames.delete(sessionToolNames.keys().next().value);
      }
    }
    return sessionToolNames.get(id);
  }
  function dropSavedSession(id) {
    if (!id) return;
    readingPositions.delete(id);
    sessionToolNames.delete(id);
    owned.delete(id);
  }
  let catalog;
  let selected;
  let inCatalog = false;
  let link;
  let receiver;
  let busy = false;
  let lockDone;
  let generation = 0;
  let joinSeq = 0;
  let reclaimTimer;
  let participantTimer;
  let bgTimer;
  let bgSeq = 0;
  let bgPolls = 0;
  const reclaimMaxTries = 6;
  const bgPollIntervalMs = 10000;
  const bgMaxPolls = 360;
  const notifyLink = () => sessionLinkChanged?.(Boolean(selected?.reclaiming));
  const cancelReclaim = () => {
    clearTimeout(reclaimTimer);
    reclaimTimer = undefined;
    if (selected?.reclaiming) {
      selected.reclaiming = false;
      notifyLink();
    }
  };
  const cancelParticipantCheck = () => {
    clearTimeout(participantTimer);
    participantTimer = undefined;
  };
  const cancelBackgroundCheck = () => {
    clearTimeout(bgTimer);
    bgTimer = undefined;
    bgSeq++;
    bgPolls = 0;
  };
  function setActionDisabled(el, disabled) {
    if (!disabled) {
      el.disabled = false;
      el.removeAttribute("tabindex");
      el.setAttribute("aria-disabled", "false");
      return;
    }
    el.setAttribute("aria-disabled", "true");
    if (document.activeElement === el) {
      el.disabled = false;
      el.tabIndex = -1;
    } else {
      el.disabled = true;
      el.removeAttribute("tabindex");
    }
  }
  for (const id of ["new-session", "acquire", "reload-history", "load-earlier", "older", "newer", "latest", "stop", "send", "steer"]) {
    $(id).addEventListener("blur", (event) => {
      const el = event.currentTarget;
      if (el.getAttribute("aria-disabled") === "true") {
        el.disabled = true;
        el.removeAttribute("tabindex");
      }
    });
  }
  function saveReading(s) {
    if (!s?.session_id || !s.transcript) return;
    if (s.mode === "live" && !s.live) return;
    const captured = view.captureAnchor();
    if (!captured) return;
    readingPositions.delete(s.session_id);
    readingPositions.set(s.session_id, {
      ...captured,
      mode: s.mode,
      cursors: [...s.cursors],
      validator: s.validator,
    });
    while (readingPositions.size > maxSavedPositions) {
      readingPositions.delete(readingPositions.keys().next().value);
    }
  }
  const active = (s) => selected === s;
  const controller = () => catalog?.role === "controller";
  const close = () => {
    cancelParticipantCheck();
    cancelBackgroundCheck();
    const prior = link;
    link = receiver = undefined;
    prior?.rpc.close();
  };
  async function checkBackgroundWork(s, target, {fromTimer = false} = {}) {
    if (!active(s) || link !== target || !s.live || s.authority !== "owner") return;
    const canAgents = has(target, "state_agents", "state_read_v1");
    const canTasks = has(target, "state_background_tasks", "state_read_v1");
    if (!canAgents && !canTasks) return;
    clearTimeout(bgTimer);
    bgTimer = undefined;
    if (!fromTimer) bgPolls = 0;
    const seq = ++bgSeq;
    const epoch = generation;
    const params = {session_id: s.session_id, status: "running", limit: 200};
    const calls = [];
    if (canAgents) calls.push(target.rpc.call("state_agents", params));
    if (canTasks) calls.push(target.rpc.call("state_background_tasks", params));
    const settled = await Promise.allSettled(calls);
    if (seq !== bgSeq || epoch !== generation || !active(s) || link !== target ||
        !s.live || s.authority !== "owner") return;
    const fulfilled = settled.filter((r) => r.status === "fulfilled");
    if (!fulfilled.length) {
      s.unloadWork = 0;
      if (s.backgroundWork) { s.backgroundWork = 0; paint(); }
      return;
    }
    const count = fulfilled.reduce((sum, r) => sum + (Array.isArray(r.value?.items) ? r.value.items.length : 0), 0);
    const inboxOpen = $("project-inbox")?.hidden === false;
    const capped = count > 0 && bgPolls >= bgMaxPolls;
    s.unloadWork = capped ? 0 : count;
    if (s.turn === "idle" && (!fromTimer || inboxOpen)) {
      const nextCount = capped ? 0 : count;
      if (s.backgroundWork !== nextCount) {
        s.backgroundWork = nextCount;
        paint();
      }
    }
    if (count > 0 && !capped) {
      bgPolls++;
      bgTimer = setTimeout(() => {
        bgTimer = undefined;
        void checkBackgroundWork(s, target, {fromTimer: true});
      }, bgPollIntervalMs);
    }
  }
  function markTakenOver(s) {
    s.row = {...s.row, resident: true};
    s.live = false;
    s.interrupted = false;
    s.reclaiming = false;
    s.reclaimable = false;
    s.authority = null;
    s.takenOver = true;
    s.unloadWork = 0;
    dropSavedSession(s.session_id);
    delivery.turnEnded(s.session_id);
    s.note = "Another tab or device now controls this session.";
  }
  // The one rule for an automatic exact-id reclaim on select (click, reload, deep link, Back/Forward):
  // only a resident session this tab owned. Any other resident session opens as a reader, and action()
  // offers the explicit Join live work or Reclaim session choice.
  function mayReclaim(row) {
    return Boolean(row?.resident === true && row.session_id && owned.has(row.session_id) &&
      controller() && canReplay(catalog) && reclaimable(catalog));
  }
  function action(s) {
    if (!controller() || !s || !canReplay(catalog) || !reclaimable(catalog) || s.authority) return null;
    if (s.reclaiming) return null;
    if (s.reclaimable && resident(s) && !s.interrupted) return ["Reclaim session", "reclaim"];
    if (resident(s) && !s.interrupted && has(catalog, sharedMethod, "shared_session_interaction")) return ["Join live work", "participant"];
    if ((s.interrupted || (stored(s) && s.row.in_use === false)) && has(catalog, "resume")) return ["Resume session", "owner"];
    return null;
  }
  const approvals = approvalView(async (root, source) => {
    const seen = joinSeq;
    while (busy && lockDone && selected === root && link === source) await lockDone;
    if (selected !== root || link !== source || !root.authority) return;
    if (joinSeq !== seen && root.live) return;
    await lock(root, () => join(root, source, root.authority, true, {restore: false}));
  }, (panel) => {
    if (selected?.session_id && !inCatalog) navChanged?.({session: selected.session_id, panel});
  });
  let deltaPaint = null;
  let lastPaint = -Infinity;
  // A model streams 30-100 assistant deltas a second. Each delta is already in the transcript model; only
  // the repaint waits, so the shown text catches up within one interval and any other paint shows it at once.
  function paintDelta() {
    if (deltaPaint !== null) return;
    const wait = lastPaint + deltaPaintMs - performance.now();
    if (wait <= 0) paint();
    else deltaPaint = setTimeout(() => { deltaPaint = null; paint(); }, wait);
  }
  function paint(reset = false, anchor = null) {
    if (deltaPaint !== null) { clearTimeout(deltaPaint); deltaPaint = null; }
    lastPaint = performance.now();
    // Offline keeps New session in place (disabled), so a short outage does not reflow the list.
    if (catalog) $("new-session").hidden = !controller() || !has(catalog, "new_session") || !canReplay(catalog) || !reclaimable(catalog);
    setActionDisabled($("new-session"), busy || !catalog);
    notifyLink();
    const s = selected;
    const write = Boolean(!busy && s?.live && s.authority && link && reclaimable(link));
    const actionable = write && !s?.stopping;
    accessChanged?.(actionable && s.authority === "owner" ? {
      id: s.session_id, name: sessionTitle(s), project: s.project_id, link,
      idle: s.turn === "idle", backgroundWork: s.backgroundWork ?? 0,
      syncBackground: (open) => {
        if (!open) {
          cancelBackgroundCheck();
          if (active(s) && s.backgroundWork > 0) {
            s.backgroundWork = 0;
            paint();
          }
        } else if (active(s) && link && s.live && s.authority === "owner" && s.turn === "idle") {
          void checkBackgroundWork(s, link);
        }
      },
    } : null);
    const showPending = Boolean(s?.live || s?.interrupted);
    projectChanged?.(s?.project_id ?? "");
    childrenChanged?.(s ? {
      id: s.session_id, name: sessionTitle(s), row: s.row, live: s.live,
      authority: s.authority, catalog, instance: catalog?.instance,
      owner: actionable && s.authority === "owner" ? link : null,
      pendingApprovals: showPending ? s.pendingApprovals : null,
    } : null);
    approvals({
      root: s,
      link,
      live: Boolean(s?.live),
      writable: actionable,
      readOnly: Boolean(s?.live && !s.authority),
      disconnected: Boolean(s?.interrupted && !s?.live),
      inUseElsewhere: Boolean(s && !s.live && !s.interrupted && s.row?.in_use === true),
      pending: showPending ? s.pendingApprovals : null,
      truncated: showPending && s.approvalsTruncated,
      resolutions: s?.approvalResolutions,
      lastApprovalId: s?.lastApprovalId,
    });
    if (!s) return;
    const next = action(s);
    const value = s.session_id && (controller() || s.draft) ? (s.draft ??= delivery.draft(s.session_id)) : null;
    const canDeliver = write && has(link, "send", "delivery_id", "delivery_session_guard");
    const running = ["running", "tool"].includes(s.turn);
    const blocked = Boolean(value?.pending && (s.authority === "owner" || value.pending.state !== "uncertain"));
    const canSubmit = Boolean(canDeliver && value?.text.trim() && !blocked);
    const canLiveHistory = Boolean(s.mode === "live" && s.live && has(link, "session_history"));
    const firstCursor = s.transcript?.firstCursor;
    const canLiveOlder = canLiveHistory && (
      s.older ? s.next != null :
      s.transcript?.trimmed ? (firstCursor == null || firstCursor > 0) :
      s.next != null
    );
    const hasOlder = Boolean(s.transcript && s.cursors.length < 128 &&
      (s.mode === "live" ? canLiveOlder : s.next != null));
    const canOlder = Boolean(!busy && hasOlder);
    const canNewer = Boolean(!busy && s.older);
    const canStop = Boolean(write && running && has(link, "abort") && !s.stopping);
    $("access").textContent = s.reclaimable && resident(s) && !s.authority && !s.interrupted ? "Owner disconnected" :
      s.live ? ({owner: "Live · owner", participant: "Live · participant"}[s.authority] ?? "Live · read-only") :
      s.interrupted ? "Interrupted" :
      s.reclaiming ? "Reconnecting…" :
      s.mode === "stored" ? "Stored · read-only" : "No live access";
    $("acquire").hidden = !next;
    setActionDisabled($("acquire"), busy);
    if (next) $("acquire").textContent = next[0];
    $("reload-history").hidden = !catalog || !s.session_id || s.interrupted;
    setActionDisabled($("reload-history"), busy);
    const bg = !running && s.backgroundWork > 0 ?
      ` · ${s.backgroundWork} ${s.backgroundWork === 1 ? "background task" : "background tasks"} running` : "";
    const approvalHint = !controller() ? "" : isPhoneLayout() ? "tap Approvals to review" : "review in Pending approvals below";
    const stateText = running ? (s.turn === "tool" ? "Tool running" : "Turn running") : (s.stopped ? "Turn stopped." : s.transcript?.failed ? "Turn failed" : "Ready");
    // Without a transcript the note is the pane's empty text; do not repeat it in the footer.
    $("session-status").textContent = (s.transcript ? s.note : "") || (s.live ? `${stateText}${bg}${s.approvals ? ` · ${s.approvals} ${s.approvals === 1 ? "approval" : "approvals"} waiting${approvalHint ? ` · ${approvalHint}` : ""}` : ""}` : "");
    $("history-position").textContent = s.older ? `History · ${s.cursors.length} ${s.cursors.length === 1 ? "page" : "pages"} back` :
      s.transcript?.trimmed ? (canLiveHistory ? "Recent window · use Older for earlier entries" : "Recent window · older entries omitted") : "Newest page";
    if (s.older) $("transcript").dataset.browsingHistory = "true";
    else delete $("transcript").dataset.browsingHistory;
    const loadEarlier = $("load-earlier");
    if (!hasOlder && document.activeElement === loadEarlier) {
      $("transcript-scroll").focus({preventScroll: true});
    }
    loadEarlier.hidden = !hasOlder;
    setActionDisabled(loadEarlier, !canOlder);
    $("transcript-nav").hidden = !s.transcript;
    setActionDisabled($("older"), !canOlder);
    setActionDisabled($("newer"), !canNewer);
    setActionDisabled($("latest"), busy || !s.transcript);
    $("composer").hidden = !value || !(s.authority || s.interrupted || value.text || value.pending);
    if (value && $("draft").value !== value.text) $("draft").value = value.text;
    syncDraftHeight();
    setActionDisabled($("send"), !canSubmit || running);
    setActionDisabled($("steer"), !canSubmit || !running || !has(link, "steer"));
    setActionDisabled($("stop"), !canStop);
    $("check-delivery").hidden = !write || s.authority !== "owner" || !has(link, "delivery_status", "delivery_id") ||
      value?.pending?.state !== "uncertain";
    $("delivery-status").textContent = value?.notice || (write && !canDeliver ? "This server did not negotiate guarded delivery. Update zeta to send." : "");
    const emptyText = !s.transcript ? (s.note || "No transcript loaded.") :
      (s.older && s.olderEmptyReason) ? s.olderEmptyReason :
      (hasOlder || s.older || s.transcript.trimmed) ? "No messages on this page." : "No messages yet.";
    const canCopy = Boolean(value && controller() && !value.pending);
    view.update(s.older ?? s.transcript, emptyText, reset, anchor, {canCopy, hasEarlier: hasOlder, canLoadEarlier: canOlder});
  }
  let selectedAt = -Infinity; // when the selection began or gained access; an older list read cannot reset it
  function initialize(row, note, {focus = true, reclaiming = false} = {}) {
    selectedAt = performance.now();
    hideSetup();
    saveReading(selected);
    cancelReclaim();
    close();
    generation++;
    receiver = undefined;
    inCatalog = false;
    selected = {
      row, ...row, note, cursors: [], olderEmptyReason: "", eventRevision: 0,
      reclaiming, reclaimable: false, takenOver: false, unloadWork: 0,
    };
    view.show(selected);
    catalogChanged();
    paint(true);
    if (focus) $("session-title").focus();
    return selected;
  }
  function lock(s, work) {
    if (busy || !active(s)) return Promise.resolve();
    busy = true;
    paint();
    const epoch = generation;
    const run = (async () => {
      try { await work(); }
      catch (error) { if (active(s) && epoch === generation) s.note = failed(error); }
      finally {
        if (lockDone === run) lockDone = undefined;
        if (epoch === generation) {
          busy = false;
          paint();
        }
      }
    })();
    lockDone = run;
    return run;
  }
  function hasLeadingUnnamedTool(transcript) {
    if (!transcript?.entries?.size) return false;
    for (const row of transcript.entries.values()) {
      if (row.kind !== "tool") return false;
      if (row.name === "Tool") return true;
    }
    return false;
  }
  function collectToolNames(names, messages) {
    if (!names || !Array.isArray(messages)) return;
    for (const row of messages) {
      if (Array.isArray(row?.content)) {
        for (const block of row.content) {
          if (block?.type === "tool_use" && block.tool_call?.id && typeof block.tool_call.name === "string" && block.tool_call.name) {
            rememberToolName(names, block.tool_call.id, block.tool_call.name);
          }
        }
      }
      const res = row?.tool_result;
      if (res?.tool_call_id) {
        const name = (typeof res.tool_name === "string" && res.tool_name) || (typeof res.name === "string" && res.name) || "";
        if (name) rememberToolName(names, res.tool_call_id, name);
      }
    }
  }
  async function resolveLeadingToolNames(s, pageTranscript, {mode, cursor, validator, target, connection}) {
    if (!pageTranscript || cursor == null || !hasLeadingUnnamedTool(pageTranscript)) return;
    const names = s?.session_id ? (s.toolNames ??= getToolNames(s.session_id)) : null;
    if (!names) return;
    if (mode === "live" && (!s.live || !target || link !== target || !validator || !has(target, "session_history"))) return;
    if (mode === "stored" && (!connection || catalog !== connection || !has(connection, "session_history_read", "session_history_read_v1"))) return;
    const epoch = generation;
    try {
      const prev = mode === "stored" ?
        await readStored(s, cursor, 12) :
        await target.rpc.call("session_history", {session_id: s.session_id, before: cursor, history_validator: validator});
      if (epoch !== generation || !active(s)) return;
      if (mode === "live" && (!s.live || link !== target)) return;
      if (mode === "stored" && catalog !== connection) return;
      if (!Array.isArray(prev?.messages)) return;
      collectToolNames(names, prev.messages);
      pageTranscript.resolveToolNames(names);
      if (s.transcript && s.transcript !== pageTranscript) s.transcript.resolveToolNames(names);
    } catch { /* Best-effort bounded name lookup; keep fallback when history changed or unavailable. */ }
  }
  function setPage(s, response, mode, pageEnd = response?.history_validator?.end, {hasNewer = false, fidelity = false} = {}) {
    if (!Array.isArray(response?.messages)) throw new Error("Invalid history page");
    const names = s?.session_id ? (s.toolNames ??= getToolNames(s.session_id)) : null;
    const transcript = projection(names, {fidelity});
    if (mode === "live") {
      const base = response.next_before ?? 0;
      let groupCount = 0;
      for (const row of response.messages) if (endsHistoryGroup(row)) groupCount++;
      const exact = Number.isSafeInteger(pageEnd) && base + groupCount === pageEnd;
      let group = base;
      for (const row of response.messages) {
        const meta = {
          ...(typeof row?.id === "string" ? {rowId: row.id} : {}),
          ...(exact ? {cursor: group} : {}),
          groupKey: group,
        };
        transcript.message(row, undefined, meta);
        const settled = staticSettleState(row);
        if (settled) transcript.settleStaticTools(settled);
        if (endsHistoryGroup(row)) group++;
      }
      if (hasNewer) {
        const keepIds = new Set();
        if (s?.live && ["running", "tool"].includes(s.turn)) {
          for (const entry of s.transcript?.entries.values() ?? []) {
            if (entry.kind === "tool" && entry.state === "Running" && entry.toolId) keepIds.add(entry.toolId);
          }
        }
        transcript.settleStaticTools("Result on newer page", {keepIds});
      }
      const next = transcript.trimmed && Number.isSafeInteger(transcript.firstCursor) ?
        (transcript.firstCursor > 0 ? transcript.firstCursor : null) : response.next_before;
      return {transcript, next, validator: response.history_validator};
    }
    let storedGroup = 0;
    for (const row of response.messages) {
      const meta = {
        ...(typeof row?.id === "string" ? {rowId: row.id} : {}),
        groupKey: storedGroup,
      };
      transcript.message(row, undefined, meta);
      const settled = staticSettleState(row);
      if (settled) transcript.settleStaticTools(settled);
      if (endsHistoryGroup(row)) storedGroup++;
    }
    // A snapshot of a session another process still runs may show a tool that is really running.
    if (hasNewer) transcript.settleStaticTools("Result on newer page");
    else if (s?.row?.in_use !== true) transcript.settleStaticTools("Done");
    return {transcript, next: response.next_cursor, validator: response.history_validator};
  }
  async function readStored(s, cursor, limit = 48) {
    const connection = catalog;
    const response = await connection.rpc.call("session_history_read", {session_id: s.session_id,
      limit, max_bytes: 524288, ...(cursor != null && {cursor})});
    if (catalog !== connection) throw new Error("Catalog changed");
    return response;
  }
  async function read(s, {restore = true, tryReclaim = false} = {}) {
    if (resident(s) && canReplay(catalog)) {
      if (tryReclaim) {
        s.reclaiming = true;
        s.note = "Reconnecting to your session…";
        paint();
        try {
          await connect(s, "owner", null, {id: s.session_id, instance: catalog.instance}, {restore});
          return;
        } catch (error) {
          close();
          if (!active(s) || !catalog) return;
          if (!ownerConnected(error)) {
            s.reclaiming = false;
            throw error;
          }
          try {
            await connect(s, "reader", null, null, {restore});
            return;
          } catch (readerError) {
            close();
            if (active(s)) s.reclaiming = false;
            throw readerError;
          }
        }
      }
      return connect(s, "reader", null, null, {restore});
    }
    if (!stored(s) || !has(catalog, "session_history_read", "session_history_read_v1")) {
      s.note = s.row.in_scope === false ? "This session is outside this server’s project scope." :
        "History is unavailable with this connection. Check the session’s scope or refresh the list.";
      return;
    }
    const connection = catalog;
    const response = await readStored(s);
    if (!active(s) || catalog !== connection) return;
    const fidelity = hasFeature(connection, "session_history_fidelity");
    Object.assign(s, setPage(s, response, "stored", undefined, {fidelity}), {mode: "stored", newest: response.next_cursor, cursors: [], older: null, olderEmptyReason: "",
      note: s.row.in_use ? "Owned by another process. This is a stored snapshot, not a live feed." :
        action(s) ? "Stored history. Resume to work here." : "Stored snapshot. This connection is read-only."});
    let anchor = null;
    const saved = restore ? readingPositions.get(s.session_id) : null;
    if (saved && saved.mode === "stored") {
      if (saved.cursors.length) {
        try {
          const olderResp = await readStored(s, saved.cursors.at(-1));
          if (!active(s) || catalog !== connection) return;
          const olderPage = setPage(s, olderResp, "stored", undefined, {hasNewer: true, fidelity});
          s.cursors = [...saved.cursors];
          s.older = olderPage.transcript;
          s.next = olderPage.next;
          if (!saved.follow) anchor = saved.anchor;
        } catch { /* Fall back to the newest stored page if a saved cursor is invalid. */ }
      } else if (!saved.follow) {
        anchor = saved.anchor;
      }
    }
    await resolveLeadingToolNames(s, s.older ?? s.transcript, {
      mode: "stored", cursor: s.next, connection,
    });
    if (!active(s) || catalog !== connection) return;
    paint(true, anchor);
  }
  async function reconcileSettledTools(s, target, {final = false} = {}) {
    if (!s?.transcript?.hasUnreconciledTools || !s.live || !target || link !== target || !has(target, "session_history")) return;
    const epoch = generation;
    const clearIds = final ? s.transcript.unreconciledToolIds() : null;
    try {
      const page = await target.rpc.call("session_history", {session_id: s.session_id, before: null});
      if (epoch === generation && active(s) && link === target && s.live && Array.isArray(page?.messages)) {
        if (s.transcript.reconcileTools(page.messages, {clearIds})) paint();
      }
    } catch { /* Keep the local Stopped state when history read is unavailable. */ }
  }
  async function reconcileIdlePages(s, target, record, revision, epoch, firstPage, maxPages = 3) {
    const id = s.session_id;
    const stillValid = () => epoch === generation && active(s) && link === target && s.live &&
      s.authority !== "owner" && s.draft?.pending === record && record.state === "uncertain" &&
      s.eventRevision === revision && s.turn === "idle";
    delivery.reconcile(id, firstPage.messages, {checkPending: true, idle: false});
    if (!stillValid()) return;
    let cursor = firstPage.next_before;
    const validator = firstPage.history_validator;
    for (let checked = 1; checked < maxPages && cursor != null; checked++) {
      if (!has(target, "session_history")) break;
      let olderPage;
      try {
        olderPage = await target.rpc.call("session_history", {
          session_id: id, before: cursor, history_validator: validator,
        });
      } catch { return; }
      if (!stillValid() || !Array.isArray(olderPage?.messages)) return;
      delivery.reconcile(id, olderPage.messages, {checkPending: true, idle: false});
      if (!stillValid()) return;
      cursor = olderPage.next_before;
    }
    if (stillValid()) delivery.conclude(id, record);
  }
  function scheduleParticipantCheck(s, target, delay = 0, attempt = 0) {
    cancelParticipantCheck();
    const epoch = generation;
    const record = s.draft?.pending;
    if (!record || record.state !== "uncertain" || s.authority !== "participant") return;
    const revision = s.eventRevision;
    participantTimer = setTimeout(() => {
      participantTimer = undefined;
      void verifyParticipantDelivery(s, target, record, revision, epoch, attempt);
    }, delay);
  }
  async function verifyParticipantDelivery(s, target, record, revision, epoch, attempt) {
    const currentRecord = () => epoch === generation && active(s) && link === target && s.live &&
      s.authority === "participant" && s.draft?.pending === record && record.state === "uncertain" &&
      s.eventRevision === revision;
    if (!currentRecord() || (attempt === 0 && s.turn !== "idle")) return;
    if (has(target, "status")) {
      let status;
      try { status = await target.rpc.call("status", {session_id: s.session_id}); }
      catch { return; }
      if (!currentRecord()) return;
      if (["running", "tool"].includes(status?.state)) {
        s.turn = status.state;
        paint();
        if (attempt < 5) scheduleParticipantCheck(s, target, 150, attempt + 1);
        return;
      }
      if (status?.state !== "idle") return;
      if (s.turn !== "idle") {
        s.turn = "idle";
        s.transcript?.settleTools();
        delivery.turnEnded(s.session_id);
        paint();
      }
    } else if (attempt === 0) {
      scheduleParticipantCheck(s, target, 150, 1);
      return;
    }
    if (!has(target, "session_history")) return;
    let page;
    try { page = await target.rpc.call("session_history", {session_id: s.session_id, before: null}); }
    catch { return; }
    if (!currentRecord() || s.turn !== "idle" || !Array.isArray(page?.messages)) return;
    if (!s.older) {
      const livePage = setPage(s, page, "live", undefined, {fidelity: hasFeature(target, "session_history_fidelity")});
      livePage.transcript.settleStaticTools("Done");
      Object.assign(s, livePage, {newest: livePage.next});
      paint();
    }
    await reconcileIdlePages(s, target, record, revision, epoch, page);
  }
  async function join(s, target, kind, retry = true, {restore = true} = {}) {
    const id = s.session_id;
    let invalid;
    let installed = false;
    s.live = false;
    receiver = undefined;
    const feed = replay(s, (reason) => {
      invalid = reason ?? "gap";
      if (installed) invalidate(s, target, kind, invalid);
    }, (frame) => {
      if (s.pendingApprovals === feed.pendingApprovals) s.approvals = feed.pendingApprovals.size;
      s.eventRevision = (s.eventRevision ?? 0) + 1;
      if (!frame.agent_instance_id && !frame.data?.agent_instance_id && !frame.delegated) {
        if (["agent_start", "turn_start"].includes(frame.event)) {
          s.turn = "running"; s.stopped = false; s.backgroundWork = 0; cancelParticipantCheck(); cancelBackgroundCheck();
        }
        if (["agent_end", "turn_aborted", "served_turn_end"].includes(frame.event)) {
          s.turn = "idle";
          if (frame.event === "turn_aborted" || frame.data?.reason === "aborted") s.stopped = true;
          if (installed && s.transcript?.hasUnreconciledTools) void reconcileSettledTools(s, target, {final: true});
          if (installed && s.authority === "owner") void checkBackgroundWork(s, target);
        }
        if (frame.event === "tool_start") {
          s.turn = "tool"; s.stopped = false; s.backgroundWork = 0; cancelParticipantCheck(); cancelBackgroundCheck();
        }
        if (frame.event === "tool_end") {
          if (s.turn === "tool") s.turn = "running";
          if (installed && s.authority === "owner") void checkBackgroundWork(s, target);
        }
        if (frame.event === "user_message" && frame.mode === "send") {
          s.turn = "running"; s.stopped = false; s.backgroundWork = 0; cancelParticipantCheck(); cancelBackgroundCheck();
        }
        delivery.event(id, frame, {owner: s.authority === "owner"});
        if (installed && ["agent_end", "served_turn_end"].includes(frame.event)) {
          if (s.authority === "owner" && has(target, "delivery_status", "delivery_id")) {
            void delivery.check({rpc: target.rpc, id}, s.draft);
          } else if (s.authority === "participant" && s.draft?.pending?.state === "uncertain") {
            scheduleParticipantCheck(s, target);
          }
        }
        if (installed && frame.event === "turn_aborted" && s.authority === "participant" && s.draft?.pending?.state === "uncertain") {
          scheduleParticipantCheck(s, target);
        }
      }
      if (frame.event === "assistant_delta") paintDelta();
      else paint();
    });
    receiver = feed.receive;
    let page;
    try { page = await target.rpc.call(kind === "participant" ? sharedMethod : joinMethod, {session_id: id}); }
    catch (error) {
      if (receiver === feed.receive) receiver = undefined;
      if (retry && error.code === -32009 && active(s) && link === target) return join(s, target, kind, false, {restore});
      if (error.code === -32003 || error.code === -32602) dropSavedSession(id);
      throw error;
    }
    if (!active(s) || link !== target) {
      if (receiver === feed.receive) receiver = undefined;
      return;
    }
    if (kind === "participant" && (page.interaction?.role !== "participant" || page.interaction.session_id !== id)) {
      if (receiver === feed.receive) receiver = undefined;
      throw new Error("Invalid interaction");
    }
    const fidelity = hasFeature(target, "session_history_fidelity");
    const livePage = setPage(s, page, "live", undefined, {fidelity});
    Object.assign(s, livePage, {turn: page.status.state, mode: "live", newest: livePage.next,
      older: null, olderEmptyReason: "", cursors: [], note: "", stopped: false, interrupted: false, reclaiming: false, takenOver: false, backgroundWork: 0,
      reclaimable: kind === "reader" ? Boolean(resident(s) && s.reclaimable) : false});
    feed.install(page);
    if (invalid) {
      if (receiver === feed.receive) receiver = undefined;
      if (retry) return join(s, target, kind, false, {restore});
      throw new Error("Lost replay baseline");
    }
    installed = true;
    s.live = true;
    joinSeq++;
    s.pendingApprovals = feed.pendingApprovals;
    s.approvals = s.pendingApprovals.size;
    s.approvalsTruncated = page.status.pending_approvals_truncated === true;
    s.authority = kind === "reader" ? null : kind;
    if (s.authority === "owner" && id) owned.add(id);
    if (s.turn === "idle") s.transcript.settleStaticTools("Done");
    if (!active(s) || link !== target) return;
    let anchor = null;
    const saved = restore ? readingPositions.get(id) : null;
    if (saved && saved.mode === "live") {
      if (saved.cursors.length && saved.validator && has(target, "session_history")) {
        try {
          const savedBefore = saved.cursors.at(-1);
          const olderResp = await target.rpc.call("session_history", {
            session_id: id, before: savedBefore, history_validator: saved.validator,
          });
          if (active(s) && link === target && s.live) {
            const olderPage = setPage(s, olderResp, "live", savedBefore, {hasNewer: true, fidelity});
            s.cursors = [...saved.cursors];
            s.older = olderPage.transcript;
            s.next = olderPage.next;
            s.validator = saved.validator;
            if (!saved.follow) anchor = saved.anchor;
          }
        } catch { /* Fall back to the newest live page if saved cursor went stale. */ }
      } else if (!saved.follow) {
        anchor = saved.anchor;
      }
    }
    await resolveLeadingToolNames(s, s.older ?? s.transcript, {
      mode: "live", cursor: s.next, validator: s.validator, target,
    });
    if (!active(s) || link !== target || !s.live) return;
    paint(true, anchor);
    if (s.authority === "owner") void checkBackgroundWork(s, target);
    const canCheck = kind === "owner" && has(target, "delivery_status", "delivery_id");
    if (canCheck) {
      delivery.reconcile(id, page.messages, {checkPending: false, idle: false});
      if (active(s) && link === target) {
        await delivery.check({rpc: target.rpc, id}, s.draft);
      }
    } else {
      const record = s.draft?.pending;
      if (s.turn === "idle" && record?.state === "uncertain") {
        await reconcileIdlePages(s, target, record, s.eventRevision, generation, page);
      } else {
        delivery.reconcile(id, page.messages, {checkPending: true, idle: false});
      }
    }
  }
  function invalidate(s, target, kind, reason) {
    if (!active(s) || link !== target) return;
    s.live = false;
    receiver = undefined;
    s.note = "Live stream ended. Rejoining…";
    paint();
    if (busy) return; // The current operation will settle before an explicit reload is available.
    void lock(s, async () => {
      try { await join(s, target, kind); }
      catch (error) {
        if (reason === "session_replaced" || reason === "session_closed" || error.code === -32003) dropSavedSession(s.session_id);
        s.note = reason === "session_replaced" ? "The live session changed. Refresh the list to see its current owner." : failed(error);
        if (kind !== "owner") s.authority = null;
      }
    });
  }
  function firstUserPreview(s) {
    if (!s?.transcript?.entries) return "";
    for (const entry of s.transcript.entries.values()) {
      if (entry.kind === "user" && typeof entry.text === "string") {
        const clean = entry.text.replace(/\s+/g, " ").trim();
        if (clean) return clean.slice(0, 120);
      }
    }
    return "";
  }
  async function connect(s, kind, method, reclaim, {restore = true, params = {}} = {}) {
    const connection = catalog;
    close();
    s.live = false;
    const target = connection.open((closed) => lost(s, closed, kind), (frame, source) => {
      if (link === source && active(s)) {
        if (frame?.event === "operator_notification") {
          if (hasFeature(source, "operator_notification_v1") && frame.session_id === s.session_id) {
            const preview = s.first_message_preview || firstUserPreview(s);
            onNotice?.(frame, preview ? {...s, first_message_preview: preview} : s);
          }
          return;
        }
        receiver?.(frame);
      }
    }, reclaim?.id);
    link = target;
    let upgraded = false;
    const upgrade = target.rpc.ready.then(() => { upgraded = true; }, () => {});
    try { await target.ready; }
    catch (error) {
      await upgrade;
      if (!upgraded) throw Object.assign(error instanceof Error ? error : new Error("Upgrade failed"), {upgrade: true});
      throw error;
    }
    if (!active(s) || link !== target) return;
    if (!canReplay(target) || (kind !== "reader" && !reclaimable(target)) ||
        (reclaim && target.instance !== reclaim.instance)) throw new Error("Server or capabilities changed");
    if (method) {
      if (!has(target, method)) throw new Error("Acquisition unavailable");
      const result = await target.rpc.call(method, method === "resume" ? {session_id: s.session_id} : params);
      if (!active(s) || link !== target) return;
      if (typeof result?.session?.session_id !== "string" || (s.session_id && s.session_id !== result.session.session_id)) throw new Error("Unexpected acquired root");
      Object.assign(s, result.session);
      s.row = {...s.row, ...result.session, resident: true};
      s.authority = "owner";
      if (s.session_id) owned.add(s.session_id);
      view.show(s, {keepHidden: inCatalog});
      if (method === "new_session" && s.session_id && !inCatalog) {
        navChanged?.({session: s.session_id, panel: null});
      }
      catalogChanged(true, method);
    }
    await join(s, target, kind, true, {restore});
  }
  function scheduleReclaim(s, instance, attempt = 0) {
    clearTimeout(reclaimTimer);
    const epoch = generation;
    const delay = Math.min(5000, 300 * 2 ** attempt);
    reclaimTimer = setTimeout(() => {
      reclaimTimer = undefined;
      if (epoch !== generation || !active(s) || link || !catalog || !s.interrupted || busy) return;
      void lock(s, async () => {
        s.note = "Reconnecting to the resident session…";
        paint();
        try {
          await connect(s, "owner", null, {id: s.session_id, instance}, {restore: false});
          s.reclaiming = false;
        } catch (error) {
          if (epoch === generation && active(s)) { close(); s.live = false; }
          if (error?.code === -32014 && epoch === generation && active(s)) {
            markTakenOver(s);
          } else if (error?.upgrade && attempt + 1 < reclaimMaxTries && epoch === generation && active(s) && catalog && s.interrupted) {
            s.note = "Reconnecting to the resident session…";
            scheduleReclaim(s, instance, attempt + 1);
          } else {
            s.reclaiming = false;
            dropSavedSession(s.session_id);
            delivery.turnEnded(s.session_id);
            s.note = "Could not reclaim this session. Resume to reopen it explicitly.";
          }
        }
      });
    }, delay);
  }
  function lost(s, target, kind) {
    if (!active(s) || target !== link) return;
    if (s.reclaiming && !s.interrupted && !s.authority) return;
    close();
    s.live = false;
    s.unloadWork = 0;
    s.note = "Connection lost. Writes are disabled.";
    if (s.authority !== "owner" || kind !== "owner") {
      s.authority = null;
      paint();
      return;
    }
    s.interrupted = true;
    s.authority = null;
    if (!reclaimable(target) || !catalog) { paint(); return; }
    s.reclaiming = true;
    // A close rejects in-flight requests first; let their handlers mark uncertainty.
    scheduleReclaim(s, target.instance, 0);
    paint();
  }
  function acquire(s, kind, method, {reclaim = null, focusComposer = false, params = {}} = {}) {
    cancelReclaim();
    void lock(s, async () => {
      s.note = method === "new_session" ? "Opening a new session…" :
        reclaim ? "Reclaiming the selected session…" : "Acquiring the selected session…";
      paint();
      try {
        await connect(s, kind, method, reclaim, {restore: !method, params});
        if (active(s)) selectedAt = performance.now(); // rows read before this access are older than it
        if (focusComposer && active(s) && s.authority && !$("composer").hidden) {
          $("draft").focus();
        }
      } catch (error) {
        if (active(s)) close();
        s.live = false;
        if (method === "new_session" && error?.reason === "setup_required" && active(s)) {
          showSetup(error.data);
          return;
        }
        if (error?.code === -32014) {
          markTakenOver(s);
          return;
        }
        if (kind === "participant" && error?.code === -32003 && error?.reason === "session_mismatch" && resident(s)) {
          s.reclaimable = true;
        } else if (reclaim) {
          s.reclaimable = false;
        }
        s.interrupted ||= s.authority === "owner";
        s.authority = null;
        throw error;
      }
    });
  }
  function rowMatchesEntry(row, targetEntry) {
    if (!row || !targetEntry) return false;
    if (targetEntry.rowId && row.id === targetEntry.rowId) return true;
    if (targetEntry.kind === "tool" && targetEntry.toolId) {
      if (row.tool_result?.tool_call_id === targetEntry.toolId) return true;
      if (Array.isArray(row.content) && row.content.some((b) => b?.type === "tool_use" && b.tool_call?.id === targetEntry.toolId)) return true;
    }
    if (targetEntry.kind === "user" && targetEntry.deliveryId && row.role === "user" && row.delivery_id === targetEntry.deliveryId) return true;
    if ((targetEntry.kind === "user" || targetEntry.kind === "assistant") && row.role === targetEntry.kind && Array.isArray(row.content)) {
      return row.content.some((b) => b?.type === "text" && typeof b.text === "string" && b.text.startsWith(targetEntry.text.slice(0, 120)));
    }
    return false;
  }
  async function locateWindowAnchor(s, target) {
    const entries = [...(s.transcript?.entries.values() ?? [])];
    const anchor = entries.find((e) => e.rowId || e.toolId || e.deliveryId || e.kind === "user" || e.kind === "assistant");
    if (!anchor) return null;
    const anchorIndex = entries.indexOf(anchor);
    const nextEntry = entries[anchorIndex + 1] ?? null;
    let before = null;
    let validator;
    let fallback = null;
    let nextPageFirstRow = null;
    for (let hops = 0; hops < 6; hops++) {
      const params = before == null ? {session_id: s.session_id, before: null} :
        {session_id: s.session_id, before, history_validator: validator};
      const page = await target.rpc.call("session_history", params);
      if (!active(s) || !s.live || link !== target || !Array.isArray(page?.messages)) return null;
      validator ??= page.history_validator;
      const pageEnd = before ?? page.history_validator?.end;
      const pageStart = page.next_before ?? 0;
      let groupCount = 0;
      for (const row of page.messages) if (endsHistoryGroup(row)) groupCount++;
      let group = 0;
      const exact = Number.isSafeInteger(pageEnd) && pageStart + groupCount === pageEnd;
      const matches = [];
      for (let i = 0; i < page.messages.length; i++) {
        const row = page.messages[i];
        const g = exact ? pageStart + group : Math.max(pageStart, (pageEnd ?? groupCount) - (groupCount - group));
        if (rowMatchesEntry(row, anchor)) {
          const strong = Boolean(anchor.rowId || anchor.toolId || anchor.deliveryId);
          let follower = nextPageFirstRow;
          for (let j = i + 1; j < page.messages.length; j++) {
            if (endsHistoryGroup(page.messages[j])) { follower = page.messages[j]; break; }
          }
          if (strong || !nextEntry || !follower || rowMatchesEntry(follower, nextEntry)) matches.push(g);
        }
        if (endsHistoryGroup(row)) group++;
      }
      if (matches.length) return {cursor: matches[0], validator};
      nextPageFirstRow = page.messages.find(endsHistoryGroup) ?? nextPageFirstRow;
      fallback = page.next_before;
      if (page.next_before == null) return {cursor: null, validator};
      before = page.next_before;
    }
    return {cursor: fallback, validator};
  }
  async function older(s, {focusScroll = false} = {}) {
    if (s.mode === "live" && (!s.live || !has(link, "session_history"))) return;
    const target = link;
    let cursor = s.next;
    if (s.mode === "live" && !s.older && s.transcript?.trimmed) {
      const firstCursor = s.transcript.firstCursor;
      if (Number.isSafeInteger(firstCursor) && s.validator) {
        if (firstCursor <= 0) { s.newest = s.next = null; return; }
        s.newest = cursor = firstCursor;
      } else {
        const located = await locateWindowAnchor(s, target);
        if (!active(s) || !s.live || link !== target) return;
        if (located?.cursor == null || located.cursor <= 0) {
          s.newest = s.next = null;
          return;
        }
        s.newest = cursor = located.cursor;
        s.validator = located.validator;
      }
    }
    if (cursor == null) return;
    const connection = catalog;
    const fidelity = hasFeature(s.mode === "stored" ? connection : target, "session_history_fidelity");
    const maxEmptyOlderHops = 5;
    let hops = 0;
    let lastCursor = cursor;
    let response;
    let page;
    while (true) {
      if (s.mode === "stored") {
        response = await readStored(s, lastCursor);
      } else {
        try {
          response = await target.rpc.call("session_history", {
            session_id: s.session_id, before: lastCursor, history_validator: s.validator,
          });
        } catch (error) {
          if (error?.code !== -32009 || s.older || hops > 0 || !active(s) || !s.live || link !== target) throw error;
          const located = await locateWindowAnchor(s, target);
          if (!active(s) || !s.live || link !== target) return;
          if (located?.cursor == null || located.cursor <= 0) {
            s.newest = s.next = null;
            return;
          }
          s.newest = lastCursor = located.cursor;
          s.validator = located.validator;
          response = await target.rpc.call("session_history", {
            session_id: s.session_id, before: lastCursor, history_validator: s.validator,
          });
        }
      }
      if (!active(s) || (s.mode === "live" ? (!s.live || link !== target) : catalog !== connection)) return;
      page = setPage(s, response, s.mode, lastCursor, {hasNewer: true, fidelity});
      if (page.transcript.entries.size > 0 || page.next == null || hops >= maxEmptyOlderHops) break;
      lastCursor = page.next;
      hops++;
    }
    if (s.toolNames?.size) s.transcript?.resolveToolNames(s.toolNames);
    s.cursors.push(lastCursor); // Keep cursors, not previous pages.
    s.older = page.transcript;
    s.olderEmptyReason = page.transcript.entries.size === 0 ?
      (page.next != null ?
        "This history slice contains only background or internal events. Click Older to keep looking." :
        "No visible messages in this earlier history (only background or internal events).") :
      "";
    s.next = page.next;
    await resolveLeadingToolNames(s, page.transcript, {
      mode: s.mode, cursor: page.next, validator: s.validator, target, connection,
    });
    if (!active(s) || (s.mode === "live" ? (!s.live || link !== target) : catalog !== connection)) return;
    if (s.mode === "live" && s.authority !== "owner" && s.draft?.pending?.state === "uncertain") {
      delivery.reconcile(s.session_id, response.messages, {checkPending: true, idle: false});
    }
    paint(true);
    if (focusScroll && $("transcript-scroll").offsetHeight &&
        (document.activeElement === $("load-earlier") || document.activeElement === document.body)) {
      $("transcript-scroll").focus({preventScroll: true});
    }
  }
  const triggerOlder = (focusScroll = false) => {
    const s = selected;
    void lock(s, () => older(s, {focusScroll}));
  };
  $("load-earlier").onclick = () => {
    if ($("load-earlier").getAttribute("aria-disabled") === "true") return;
    triggerOlder(true);
  };
  $("older").onclick = () => {
    if ($("older").getAttribute("aria-disabled") === "true") return;
    triggerOlder(false);
  };
  $("newer").onclick = () => {
    if ($("newer").getAttribute("aria-disabled") === "true") return;
    const s = selected;
    if (!s || !s.older || busy) return;
    s.cursors.pop();
    if (!s.cursors.length) { latest(s); return; }
    s.next = s.cursors.pop();
    void lock(s, () => older(s));
  };
  function latest(s) {
    s.cursors = [];
    s.older = null;
    s.olderEmptyReason = "";
    s.next = s.newest;
    paint(true);
    view.latest();
  }
  $("latest").onclick = () => {
    if ($("latest").getAttribute("aria-disabled") === "true") return;
    if (selected && !busy) latest(selected);
  };
  $("reload-history").onclick = () => {
    if ($("reload-history").getAttribute("aria-disabled") === "true") return;
    const s = selected;
    void lock(s, () => s.authority && link ? join(s, link, s.authority, true, {restore: false}) : read(s, {restore: false}));
  };
  function showCatalog({fromHistory = false} = {}) {
    saveReading(selected);
    approvals.closePanel?.(null, {fromHistory: true});
    inCatalog = true;
    view.catalog();
    if (!fromHistory) navChanged?.({session: null, panel: null});
  }
  function revealSelected() {
    if (!selected?.session_id) return false;
    const wasHidden = inCatalog || !$("transcript-scroll").offsetHeight;
    inCatalog = false;
    view.show(selected, {reveal: true});
    const saved = wasHidden ? readingPositions.get(selected.session_id) : null;
    paint(false, saved && !saved.follow ? saved.anchor : null);
    $("session-title").focus();
    return true;
  }
  $("back-sessions").onclick = () => showCatalog();
  $("head-toggle")?.addEventListener("click", () => {
    const transcript = $("transcript");
    const nextOpen = transcript.dataset.headOpen !== "true";
    if (nextOpen) transcript.dataset.headOpen = "true";
    else delete transcript.dataset.headOpen;
    $("head-toggle").setAttribute("aria-expanded", String(nextOpen));
  });
  function startNewSession(params = {}) {
    if ($("new-session").getAttribute("aria-disabled") === "true" || busy || !catalog) return;
    acquire(initialize({name: "New session"}, "Opening a new session…"), "owner", "new_session", {focusComposer: true, params});
  }
  // The server refused New session until setup is done: show its recovery steps in the session list,
  // with no session view left behind.
  let setupShownAt = -Infinity;
  function showSetup(data) {
    setupShownAt = performance.now();
    selected = undefined;
    view.show(null);
    inCatalog = true;
    view.catalog();
    catalogChanged();
    renderSetup($("setup-card"), data, startNewSession);
    $("setup-title").focus();
  }
  function hideSetup() {
    $("setup-card").hidden = true;
    $("setup-card").replaceChildren();
  }
  $("new-session").onclick = () => startNewSession();
  $("acquire").onclick = () => {
    if ($("acquire").getAttribute("aria-disabled") === "true") return;
    const s = selected;
    const next = action(s);
    if (!next) return;
    if (next[1] === "reclaim") {
      acquire(s, "owner", null, {reclaim: {id: s.session_id, instance: catalog.instance}, focusComposer: true});
    } else {
      acquire(s, next[1], next[1] === "owner" ? "resume" : null, {focusComposer: true});
    }
  };
  const targetDelivery = () => ({id: selected.session_id, rpc: link.rpc, owner: selected.authority === "owner"});
  $("draft").oninput = () => {
    const value = selected?.draft;
    if (!value) return;
    value.text = $("draft").value;
    value.revision++;
    syncDraftHeight();
    paint();
  };
  function submit(method) {
    if ($(method).disabled || $(method).getAttribute("aria-disabled") === "true" || $("composer").hidden) return;
    const s = selected;
    s.note = "";
    const priorTurn = s.turn;
    const startRevision = s.eventRevision;
    if (method === "send") { s.turn = "running"; s.stopped = false; s.backgroundWork = 0; cancelBackgroundCheck(); }
    const source = link;
    void delivery.submit(targetDelivery(), s.draft, method).then(async (accepted) => {
      if (!accepted && active(s) && s.eventRevision === startRevision && method === "send" && !s.draft?.pending) {
        s.turn = priorTurn;
        paint();
      }
      if (active(s) && !$("composer").hidden && !$("draft").disabled) {
        $("draft").focus();
      }
      // The first message names an untitled session: refresh its list row.
      if (accepted && method === "send" && active(s) && !s.first_message_preview) catalogChanged(true);
      if (!active(s) || link !== source || !s.live || !has(source, "status")) return;
      try {
        const revision = s.eventRevision;
        const status = await source.rpc.call("status", {session_id: s.session_id});
        if (active(s) && link === source && s.live && s.eventRevision === revision && ["idle", "tool", "running"].includes(status?.state)) {
          s.turn = status.state;
          if (s.turn === "idle") {
            s.transcript?.settleTools();
            delivery.turnEnded(s.session_id);
            void reconcileSettledTools(s, source, {final: true});
            if (s.authority === "owner") void checkBackgroundWork(s, source);
          }
          paint();
          if (s.turn === "idle" && s.authority === "participant" && s.draft?.pending?.state === "uncertain") {
            scheduleParticipantCheck(s, source);
          }
        }
      } catch { /* The live stream or a fresh join remains authoritative. */ }
    });
  }
  $("composer").onsubmit = (event) => { event.preventDefault(); submit("send"); };
  $("draft").onkeydown = (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault();
      if (event.repeat) return;
      const running = ["running", "tool"].includes(selected?.turn);
      submit(running ? "steer" : "send");
    }
  };
  $("steer").onclick = () => submit("steer");
  $("check-delivery").onclick = () => {
    if (!$("check-delivery").hidden) void delivery.check(targetDelivery(), selected.draft);
  };
  $("stop").onclick = async () => {
    if ($("stop").getAttribute("aria-disabled") === "true") return;
    const s = selected;
    const source = link;
    s.stopping = true;
    paint();
    try {
      const result = await source.rpc.call("abort", {});
      if (active(s) && link === source) {
        if (result?.aborted) {
          s.turn = "idle";
          s.stopped = true;
          s.note = "";
          s.transcript?.settleTurn(true);
          delivery.turnEnded(s.session_id);
          void reconcileSettledTools(s, source);
          if (s.authority === "owner") void checkBackgroundWork(s, source);
        } else {
          s.note = "No running turn to stop.";
        }
      }
    } catch {
      if (active(s) && link === source) s.note = "Stop was not confirmed. Check the live turn state.";
    } finally {
      s.stopping = false;
      if (active(s)) {
        paint();
        if (!$("composer").hidden && !$("draft").disabled) {
          $("draft").focus();
        }
      }
    }
  };
  window.addEventListener("beforeunload", (event) => {
    if (selected?.live && selected.authority === "owner" && selected.unloadWork > 0) {
      event.preventDefault();
      event.returnValue = "";
    }
  });
  return {
    get id() { return selected?.session_id; },
    get viewingSession() { return Boolean(selected?.session_id && !inCatalog); },
    get busy() { return busy; },
    async settled() { while (busy && lockDone) await lockDone; },
    showCatalog,
    revealSelected,
    openApprovals(opts) { return Boolean(approvals.openPanel?.(opts)); },
    closeApprovals(focusTarget = null, opts) { approvals.closePanel?.(focusTarget, opts); },
    attach(state) {
      owned.attach(state?.instance);
      catalog = state;
      paint();
    },
    offline() {
      hideSetup();
      saveReading(selected);
      catalog = undefined;
      cancelReclaim();
      generation++;
      busy = false;
      lockDone = undefined;
      close();
      sessionToolNames.clear();
      if (selected) {
        selected.interrupted ||= selected.authority === "owner";
        selected.reclaiming = false;
        selected.live = false;
        selected.authority = null;
        selected.unloadWork = 0;
        selected.note = "Offline. Connect to read or resume this session.";
      }
      paint();
    },
    syncRows(rows, {presentIds = null, listed = false, startedAt = -Infinity, rowsAt = startedAt} = {}) {
      if (!catalog || busy || !Array.isArray(rows)) return;
      // A list read after the setup card appeared, and with sessions, replaces that stale card.
      if (listed && startedAt > setupShownAt) hideSetup();
      for (const row of rows) {
        if (!row?.session_id || row.resident === true) continue;
        owned.delete(row.session_id);
        if (readingPositions.get(row.session_id)?.mode === "live") readingPositions.delete(row.session_id);
      }
      if (presentIds) {
        for (const id of [...readingPositions.keys()]) {
          if (!presentIds.has(id)) dropSavedSession(id);
        }
      }
      // Rows requested before the current selection began (a new session opening) cannot reset it.
      if (!selected?.session_id || rowsAt < selectedAt) return;
      const fresh = rows.find((row) => row.session_id === selected.session_id);
      if (!fresh) {
        if (presentIds && !presentIds.has(selected.session_id)) dropSavedSession(selected.session_id);
        return;
      }
      const changed = fresh.resident !== selected.row.resident ||
        fresh.in_use !== selected.row.in_use ||
        fresh.in_scope !== selected.row.in_scope;
      const applyRow = (row) => {
        selected.row = row;
        selected.name = row.name;
        if (row.first_message_preview !== undefined) selected.first_message_preview = row.first_message_preview;
        if (row.cwd !== undefined) selected.cwd = row.cwd;
        if (row.created_at !== undefined) selected.created_at = row.created_at;
        if (row.updated_at !== undefined) selected.updated_at = row.updated_at;
        if (row.provider !== undefined) selected.provider = row.provider;
        if (row.model !== undefined) selected.model = row.model;
        if (row.project_id !== undefined) selected.project_id = row.project_id;
      };
      // A scheduled owner reclaim keeps the selection; a reader reload here would drop ownership.
      if (selected.reclaiming || (selected.takenOver && fresh.resident === true) ||
          (selected.authority && selected.live && fresh.resident === true)) {
        applyRow(fresh);
        view.show(selected, {keepHidden: inCatalog});
        paint();
        return;
      }
      if (changed || (!selected.live && !selected.interrupted && !selected.reclaimable && selected.mode !== "stored")) {
        const wasCatalog = inCatalog;
        const s = initialize(fresh, "Loading transcript…", {focus: false});
        if (wasCatalog) {
          inCatalog = true;
          view.catalog();
        }
        void lock(s, () => read(s));
      } else {
        applyRow(fresh);
        view.show(selected, {keepHidden: inCatalog});
        paint();
      }
    },
    select(row, {fromHistory = false} = {}) {
      if (!catalog || busy) return;
      if (row.session_id === selected?.session_id && selected.authority && selected.live && row.resident === true) {
        const wasHidden = inCatalog || !$("transcript-scroll").offsetHeight;
        inCatalog = false;
        selected.row = row;
        selected.name = row.name;
        if (row.first_message_preview !== undefined) selected.first_message_preview = row.first_message_preview;
        if (row.cwd !== undefined) selected.cwd = row.cwd;
        if (row.created_at !== undefined) selected.created_at = row.created_at;
        if (row.updated_at !== undefined) selected.updated_at = row.updated_at;
        if (row.provider !== undefined) selected.provider = row.provider;
        if (row.model !== undefined) selected.model = row.model;
        if (row.project_id !== undefined) selected.project_id = row.project_id;
        view.show(selected, {reveal: true});
        const saved = wasHidden ? readingPositions.get(selected.session_id) : null;
        paint(false, saved && !saved.follow ? saved.anchor : null);
        if (!fromHistory && row.session_id) navChanged?.({session: row.session_id, panel: null});
        $("session-title").focus();
        return;
      }
      const tryReclaim = mayReclaim(row);
      const s = initialize(row, tryReclaim ? "Reconnecting to your session…" : "Loading transcript…", {reclaiming: tryReclaim});
      if (!fromHistory && row.session_id) navChanged?.({session: row.session_id, panel: null});
      void lock(s, () => read(s, {tryReclaim}));
    },
    resume(row) {
      if (!catalog || busy || !row?.session_id) return;
      if (row.resident === true || row.in_use === true || row.in_scope === false ||
          !controller() || !has(catalog, "resume") || !canReplay(catalog) || !reclaimable(catalog)) {
        this.select(row);
        return;
      }
      if (row.session_id === selected?.session_id && selected.authority && selected.live) {
        this.select({...row, resident: true});
        return;
      }
      const s = initialize(row, "Acquiring the selected session…");
      navChanged?.({session: row.session_id, panel: null});
      acquire(s, "owner", "resume", {focusComposer: true});
    },
  };
}

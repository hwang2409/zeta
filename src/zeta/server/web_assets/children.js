import {$, phoneMedia, sessionTitle} from "./transcript.js";
import {childFeatures, childPage, childReplay, childTranscript, isTerminal} from "./child-replay.js";
import {childTree, childName} from "./child-tree.js";

const has = (link, method, feature) => link?.requests.includes(method) && link.features.includes(feature);
const hasFeature = (link, feature) => Boolean(link?.features?.includes(feature));
const note = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };
const countLabel = (n, singular) => `${n} ${n === 1 ? singular : `${singular}s`}`;
const preDeliveryRefusal = new Set([-32601, -32602, -32003, -32004, -32005, -32008, -32012, -32014]);
const dateFormat = new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeStyle: "short"});
const maxNestedRefresh = 8;
const discoverHint = "Open a run to discover its nested children.";
const storedNotice = "Stored child transcript · read-only. Refresh child agents for newer messages.";
const deliveredNotice = "Follow-up delivered.";
const readError = (error) => ({
  [-32001]: "No observer slot for this root. Close another view and refresh.",
  [-32003]: "This observer connection cannot access the selected root on this serve.",
  [-32008]: "Child access is unsupported for this role or scope.",
  [-32012]: "This run is no longer available under the selected root.",
  [-32014]: "The parent is changing owners. Refresh child agents to retry.",
  [-32601]: "This server does not support child reads for this role.",
}[error?.code] ?? "Could not read child agents. Refresh child agents to retry.");

function formatFinished(iso) {
  if (typeof iso !== "string" || !iso) return "";
  const parsed = new Date(iso);
  return Number.isFinite(parsed.valueOf()) ? `Finished ${dateFormat.format(parsed)}` : `Finished ${iso}`;
}

function formatStep(step) {
  if (typeof step !== "string" || !step) return "";
  const match = step.match(/^((?:turn \d+:\s*)?tool:\s*([^\s{]+))(?:\s+([\s\S]+))?$/);
  if (!match) return step;
  const [, prefix, , rest] = match;
  if (!rest) return prefix;
  const trimmed = rest.trim();
  if (trimmed.startsWith("{")) {
    try {
      const parsed = JSON.parse(trimmed);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        const desc = typeof parsed.description === "string" && parsed.description.trim();
        return desc ? `${prefix} · ${desc}` : prefix;
      }
    } catch {
      const descMatch = trimmed.match(/"description"\s*:\s*"((?:[^"\\]|\\.)*)"/);
      if (descMatch) {
        try {
          const desc = JSON.parse(`"${descMatch[1]}"`).trim();
          if (desc) return `${prefix} · ${desc}`;
        } catch { /* fall through */ }
      }
      return prefix;
    }
    return prefix;
  }
  return step;
}

function formatToolCallStep(toolCall) {
  const name = typeof toolCall?.name === "string" && toolCall.name ? toolCall.name : "tool";
  const args = toolCall?.arguments;
  const desc = args && typeof args === "object" && typeof args.description === "string" ? args.description.trim() : "";
  return desc ? `tool: ${name} · ${desc}` : `tool: ${name}`;
}

function showsNestedHint(row) {
  return Boolean(row && (
    /\btool:\s*agent\b/i.test(row.current_step ?? "") ||
    row.has_children === true ||
    (Number.isInteger(row.child_count) && row.child_count > 0)
  ));
}

function validatorKey(validator) {
  return validator ? JSON.stringify([validator.end ?? null, validator.entry_id ?? null, validator.repair_generation ?? null]) : "";
}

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

export function childrenView(onNavChange = null) {
  const panel = $("children"), draft = $("child-draft"), detail = $("child-detail");
  const transcript = childTranscript(() => void older());
  const tree = childTree(select);
  let root, scope, selection;
  let pendingChildId = null;
  let savedRootScroll = null;
  let shownRows; // the last tree, kept on screen while a reopened panel reads it again
  let fastRefreshTimer;
  const drafts = new Map();
  const nested = new Map();
  const staleNested = new Set();
  const childHints = new Set();
  const paneOpen = () => !panel.hidden;
  const params = (s) => ({session_id: root.id, run_id: s.id});
  const unsupported = () => !root?.catalog?.connected ? "Offline. Connect to read child agents." :
    root.row.in_scope === false ? "The parent is outside this server’s project scope." : "";
  // Not resident here (stored, or owned by another process): serve reads the whole tree
  // from stored data, read-only; follow-ups need the parent open on this serve.
  const storedRoot = () => !(root.live || root.row.resident === true);
  const canFollowUp = () => !storedRoot() && root.catalog?.role === "controller" && has(root.owner, "child_run_send", "child_runs");

  for (const id of ["child-refresh", "child-older", "child-latest"]) {
    $(id).addEventListener("blur", (event) => {
      const el = event.currentTarget;
      if (el.getAttribute("aria-disabled") === "true") {
        el.disabled = true;
        el.removeAttribute("tabindex");
      }
    });
  }

  function stopReader() {
    const prior = scope;
    scope = undefined;
    clearTimeout(prior?.timer);
    clearTimeout(fastRefreshTimer);
    fastRefreshTimer = undefined;
    prior?.link.rpc.close();
    if (selection) {
      selection.receiver = null;
      selection.stream = null;
      selection.live = false;
      selection.joining = false;
      selection.paging = false;
      selection.syncing = false;
      selection.syncAgain = false;
    }
  }
  function close(focus = false, {fromHistory = false} = {}) {
    pendingChildId = null;
    if (!paneOpen()) return;
    shownRows = scope?.rows ?? shownRows;
    panel.hidden = true;
    $("transcript").classList.remove("child-view-open");
    if (savedRootScroll != null) {
      $("transcript-scroll").scrollTop = savedRootScroll;
      savedRootScroll = null;
    }
    stopReader();
    if (!fromHistory) onNavChange?.(null, null);
    if (focus) $("open-children").focus();
  }
  function updateBackRoot() {
    const back = $("child-back-root");
    const count = root?.pendingApprovals?.size ?? 0;
    back.textContent = count ? `Parent transcript · Approvals (${count})` : "Parent transcript";
    back.dataset.pending = count ? "true" : "false";
  }
  function approvalRunIds() {
    const runs = new Set();
    for (const req of root?.pendingApprovals?.values() ?? []) {
      const runId = req?.agent_instance_id ?? req?.data?.agent_instance_id;
      if (typeof runId === "string" && runId) runs.add(runId);
    }
    if (selection?.live && selection.stream?.hasPendingApprovals()) runs.add(selection.id);
    return runs;
  }
  function clearSelection() {
    if (!selection) return;
    selection.receiver = null;
    selection.stream = null;
    selection.live = false;
    selection.joining = false;
    selection.paging = false;
    selection.syncing = false;
    selection.syncAgain = false;
    selection = undefined;
  }
  function open({fromHistory = false, childId = null} = {}) {
    if (!root) return false;
    pendingChildId = childId || null;
    if (paneOpen()) {
      if (childId && known(childId)) {
        pendingChildId = null;
        select(childId, {fromHistory: true});
      } else if (!childId) {
        const priorId = selection?.id;
        clearSelection();
        panel.dataset.narrow = "tree";
        paint();
        if (priorId) tree.focus(priorId);
        else $("children-title").focus();
      }
      return true;
    }
    if (fromHistory && (!childId || (selection && selection.id !== childId))) clearSelection();
    const layout = document.querySelector(".layout");
    if (layout?.dataset.panel) {
      delete layout.dataset.panel;
      $("open-approvals")?.setAttribute("aria-expanded", "false");
      $("open-inbox")?.setAttribute("aria-expanded", "false");
    }
    savedRootScroll = $("transcript-scroll").scrollTop;
    $("transcript").classList.add("child-view-open");
    panel.dataset.narrow = "tree";
    panel.hidden = false;
    updateBackRoot();
    note("children-root", [`Parent: ${root.name || sessionTitle(root.row)}`, root.id].filter(Boolean).join(" · "));
    if (!fromHistory) onNavChange?.("children", childId || selection?.id || null);
    $("children-title").focus();
    void refresh();
    return true;
  }
  const known = (id) => scope?.rows?.get(id) ?? nested.get(id);
  function discover(s, rows, older = false) {
    const seen = new Set();
    for (const frame of rows) {
      const row = frame?.child;
      if (!["child_started", "child_progress", "child_ended"].includes(frame?.event) ||
        frame.session_id !== root.id || row?.session_id !== root.id || row.parent_run_id !== s.id ||
        row.run_id !== frame.run_id || typeof row.run_id !== "string" || !row.run_id.startsWith(`${s.id}:`) ||
        row.run_id.slice(s.id.length + 1).includes(":")) continue;
      seen.add(row.run_id);
      const existing = nested.get(row.run_id);
      if ((older && existing) || (nested.size >= 1000 && !existing)) continue;
      if (frame.event === "child_started" && existing) continue;
      if (frame.event === "child_progress" && existing && isTerminal(existing.status)) continue;
      const {accepts_send: _ignored, ...fact} = row;
      nested.set(row.run_id, fact); // Lifecycle rows are never write authority.
      if (isTerminal(fact.status) || frame.event !== "child_started") staleNested.delete(row.run_id);
      if (showsNestedHint(fact)) childHints.add(row.run_id);
    }
    return seen;
  }
  function scheduleFastRefresh() {
    if (!scope || fastRefreshTimer || !paneOpen()) return;
    fastRefreshTimer = setTimeout(() => {
      fastRefreshTimer = undefined;
      if (paneOpen() && scope) void refresh(false);
    }, 250);
  }
  async function syncSelectedHistory(s, reader = scope) {
    if (!s || !reader || scope !== reader || selection !== s || !s.live || !s.stream ||
        !has(reader.link, "child_run_history", "child_run_history")) return;
    if (s.syncing) { s.syncAgain = true; return; }
    s.syncing = true;
    try {
      const page = await reader.link.rpc.call("child_run_history", params(s));
      if (scope !== reader || selection !== s || !s.live || !s.stream) return;
      const nextKey = validatorKey(page.history_validator);
      if (nextKey !== s.lastValidatorKey || s.stream.hasUncommittedAssistant()) {
        discover(s, page.messages);
        s.newest = s.stream.syncHistory(page);
        s.lastValidatorKey = nextKey;
        paint();
      }
    } catch { /* Keep the active live stream if a history reconciliation read fails. */ }
    finally {
      s.syncing = false;
      if (s.syncAgain) {
        s.syncAgain = false;
        if (scope === reader && selection === s && s.live) void syncSelectedHistory(s, reader);
      }
    }
  }
  function select(id, {fromHistory = false} = {}) {
    if (!scope?.rows || !known(id)) return;
    if (selection?.id !== id) {
      if (!drafts.has(id)) drafts.set(id, {text: "", revision: 0, notice: "", pending: false, uncertain: false, queued: false});
      selection = {id, draft: drafts.get(id)};
      panel.dataset.narrow = "detail";
      if (!fromHistory) onNavChange?.("children", id);
      paint(true);
      void join();
    } else {
      const wasTree = panel.dataset.narrow !== "detail";
      panel.dataset.narrow = "detail";
      if (!fromHistory && wasTree) onNavChange?.("children", id);
    }
    $("child-title").focus();
  }
  function hasUndiscoveredNested() {
    const discoveredParents = new Set();
    for (const row of nested.values()) {
      if (row.parent_run_id) discoveredParents.add(row.parent_run_id);
    }
    for (const id of childHints) {
      if (!discoveredParents.has(id)) return true;
    }
    return false;
  }
  function writeScope(s, row) {
    if (storedRoot()) return ""; // the replay status already says the transcript is read-only
    if (!scope?.rows || !s?.live || !root.catalog?.connected) return "Live child access is required to send.";
    if (root.catalog.role === "observer") return "Observer · read-only. Only the parent owner can send to this child.";
    if (root.authority === "participant") return "Participant · read-only for child follow-ups. Root writes remain available in the parent transcript.";
    if (!has(root.owner, "child_run_send", "child_runs")) return "Only the live parent owner can send follow-ups.";
    if (isTerminal(row?.status) && s.draft.notice === deliveredNotice) return "";
    if (scope.rows.get(s.id)?.accepts_send !== true) return "This child is not accepting follow-ups now.";
    return "Queues at the child’s next safe point.";
  }
  function paint(reset = false) {
    if (!paneOpen()) return;
    updateBackRoot();
    setActionDisabled($("child-refresh"), Boolean(scope?.manualListing));
    if ($("child-list-status").textContent === discoverHint && nested.size > 0 && !hasUndiscoveredNested()) {
      note("child-list-status", "");
    }
    const s = selection;
    const listedRow = scope?.rows?.get(s?.id);
    const row = listedRow ?? nested.get(s?.id) ?? s?.baseline;
    tree.update(scope?.rows ?? shownRows, nested, s?.id, {stale: staleNested, hints: childHints, approvals: approvalRunIds()});
    detail.hidden = !s;
    $("child-detail-empty").hidden = Boolean(s);
    note("child-detail-empty-help", canFollowUp() ?
      "Select a child run to inspect its transcript and send follow-ups." : "Select a child run to read its transcript.");
    if (!s) return;
    const terminal = isTerminal(row?.status);
    const stale = !listedRow && !terminal && staleNested.has(s.id);
    note("child-title", row ? childName(row) : s.id);
    note("child-meta", [s.id, row?.agent_type, row?.model, row?.harness].filter(Boolean).join(" · "));
    const step = terminal ? "" : formatStep(s.liveStep ?? row?.current_step);
    note("child-state", row ? [
      stale ? `last known · ${row.status}` : row.status,
      step,
      Number.isInteger(row.turns_used) && countLabel(row.turns_used, "turn"),
      Number.isInteger(row.tool_count) && countLabel(row.tool_count, "tool"),
      terminal && row.finished_at && formatFinished(row.finished_at),
    ].filter(Boolean).join(" · ") : "Child status unavailable");
    const errMsg = typeof row?.terminal_error?.message === "string" ? row.terminal_error.message.trim() : "";
    $("child-error").hidden = !errMsg;
    note("child-error", errMsg ? `Error: ${errMsg}` : "");
    const finalResult = terminal && typeof row?.final_result === "string" ? row.final_result.trim() : "";
    const showResult = Boolean(finalResult && finalResult !== errMsg);
    $("child-result").hidden = !showResult;
    note("child-result", showResult ? finalResult : "");
    const waitingApproval = Boolean(!terminal && s.live && s.stream?.hasPendingApprovals());
    note("child-replay-status", s.notice ?? (terminal && (s.live || s.newest) ?
      "Child finished · transcript complete" :
      s.live ?
        (waitingApproval ? "Live child transcript · approval waiting in Parent transcript" : "Live child transcript") :
        "Child transcript not connected."));
    const page = s.older ?? s.newest;
    note("child-position", s.older ? "Earlier child history" : page?.model.trimmed ? "Recent child history · preview limited" : page ? "Newest child history" : "");
    const hasEarlier = Boolean((s.live || s.historyOnly && scope?.rows) && page?.before != null);
    const canOlder = Boolean(hasEarlier && !s.paging);
    setActionDisabled($("child-older"), !canOlder);
    setActionDisabled($("child-latest"), !s.newest || s.paging);
    transcript(page?.model, s.joining ? "Opening child transcript…" : page ? "No messages on this page." : "No child transcript loaded.", reset, {
      hasEarlier, canLoadEarlier: canOlder,
    });
    if (terminal && s.draft.queued && !s.draft.pending && !s.draft.uncertain) {
      s.draft.queued = false;
      s.draft.notice = deliveredNotice;
    }
    const why = writeScope(s, row);
    const canWrite = scope?.rows && s.live && root.catalog?.connected && root.catalog.role === "controller" &&
      has(root.owner, "child_run_send", "child_runs") && scope.rows.get(s.id)?.accepts_send === true;
    $("child-compose").hidden = !canWrite && !s.draft.text && !s.draft.uncertain;
    draft.readOnly = !canWrite || Boolean(s.draft.pending || s.draft.uncertain);
    if (draft.value !== s.draft.text) draft.value = s.draft.text;
    $("child-send").disabled = draft.readOnly || !draft.value.trim();
    $("child-clear-uncertain").hidden = !s.draft.uncertain;
    note("child-send-scope", why);
    note("child-send-status", s.draft.notice);
  }
  function lost(reader, message) {
    if (scope !== reader) return;
    if (selection?.id) selection.baseline = reader.rows?.get(selection.id) ?? nested.get(selection.id) ?? selection.baseline;
    stopReader();
    note("child-list-status", message);
    paint();
  }
  async function refreshNested(reader) {
    if (storedRoot()) return; // a stored listing already has every depth
    const parents = new Map();
    for (const row of nested.values()) {
      if (isTerminal(row.status)) { staleNested.delete(row.run_id); continue; }
      if (!row.parent_run_id) continue;
      if (selection?.live && selection.id === row.parent_run_id) { staleNested.delete(row.run_id); continue; }
      const group = parents.get(row.parent_run_id) ?? [];
      group.push(row.run_id);
      parents.set(row.parent_run_id, group);
    }
    if (!parents.size) return;
    const canReadHistory = has(reader.link, "child_run_history", "child_run_history");
    if (!canReadHistory) {
      for (const ids of parents.values()) for (const id of ids) staleNested.add(id);
      return;
    }
    const ordered = [...parents.entries()].sort(([a], [b]) => Number(tree.isCollapsed(a)) - Number(tree.isCollapsed(b)));
    let checked = 0;
    for (const [parentId, childIds] of ordered) {
      if (scope !== reader) return;
      if (checked >= maxNestedRefresh) {
        for (const id of childIds) staleNested.add(id);
        continue;
      }
      checked++;
      try {
        const page = await reader.link.rpc.call("child_run_history", {session_id: root.id, run_id: parentId});
        if (scope !== reader) return;
        const seen = discover({id: parentId}, page.messages);
        for (const id of childIds) {
          if (seen.has(id)) staleNested.delete(id);
        }
      } catch {
        for (const id of childIds) {
          const row = nested.get(id);
          if (row && !isTerminal(row.status)) staleNested.add(id);
        }
      }
    }
  }
  async function refresh(manual = true) {
    const reason = unsupported();
    if (reason) {
      stopReader();
      note("child-list-status", reason);
      paint();
      return;
    }
    if (scope?.listing) return;
    let reader = scope;
    try {
      if (!reader) {
        const link = root.catalog.open(() => lost(reader, "Child read connection closed. Refresh child agents to reconnect."),
          (frame) => { if (scope === reader) selection?.receiver?.(frame); }, undefined, "observer", childFeatures);
        reader = scope = {link, instance: root.catalog.instance};
      }
      clearTimeout(reader.timer);
      reader.listing = true;
      if (manual) {
        reader.manualListing = true;
        note("child-list-status", "Reading child agents…");
        paint();
      }
      await reader.link.ready;
      if (scope !== reader) return;
      if (!reader.instance || reader.link.instance !== reader.instance) {
        lost(reader, "The child reader reached a different server. Reconnect before reading this root.");
        return;
      }
      if (!has(reader.link, "child_run_list", "child_runs")) {
        lost(reader, "Child listing is unsupported for this observer role or server version.");
        return;
      }
      const rows = new Map();
      let offset = 0;
      // Bounded work per refresh, including servers with a large child roster.
      do {
        const page = await reader.link.rpc.call("child_run_list", {session_id: root.id, offset, limit: 100});
        if (scope !== reader) return;
        if (!Array.isArray(page?.runs) || (page.next_offset != null &&
          (!Number.isSafeInteger(page.next_offset) || page.next_offset <= offset))) throw new Error("Invalid list");
        for (const row of page.runs) {
          if (row.session_id !== root.id || typeof row.run_id !== "string" || !row.run_id) throw new Error("Invalid child scope");
          rows.set(row.run_id, row);
          if (showsNestedHint(row)) childHints.add(row.run_id);
        }
        offset = page.next_offset;
      } while (offset != null && offset < 1000);
      reader.rows = rows;
      shownRows = undefined;
      await refreshNested(reader);
      if (scope !== reader) return;
      if (selection) {
        const latestRow = rows.get(selection.id) ?? nested.get(selection.id);
        if (latestRow) {
          const marker = `${latestRow.status}|${latestRow.last_progress_at ?? ""}|${latestRow.current_step ?? ""}`;
          if (isTerminal(latestRow.status) || marker !== selection.lastRowMarker) {
            selection.liveStep = null;
            selection.lastRowMarker = marker;
          }
        }
      }
      note("child-list-status", rows.size ? (offset != null ? "First 1,000 listed runs shown." :
        !storedRoot() && (nested.size === 0 || hasUndiscoveredNested()) ? discoverHint : "") : "No child runs under this parent.");
      if (pendingChildId && known(pendingChildId)) {
        const targetId = pendingChildId;
        pendingChildId = null;
        select(targetId, {fromHistory: true});
      } else if (pendingChildId && (!rows.size || offset == null)) {
        pendingChildId = null;
        onNavChange?.("children", null, {replace: true}); // An unknown child id leaves the link.
      }
      if (selection && !known(selection.id)) {
        selection.live = false;
        selection.receiver = null;
        selection.stream = null;
        selection.notice = "This child is not in the current run list.";
      } else if (manual && selection) void join();
      else if (selection?.live) void syncSelectedHistory(selection, reader);
      paint();
      reader.timer = setTimeout(() => void refresh(false), storedRoot() ? 15000 : 5000);
    } catch (error) {
      if (reader && scope === reader) lost(reader, readError(error));
      else if (!reader) note("child-list-status", readError(error));
    } finally {
      if (reader) {
        reader.listing = false;
        reader.manualListing = false;
      }
      if (paneOpen()) paint();
    }
  }
  async function join(s = selection, retry = true) {
    const reader = scope;
    if (!reader?.rows || !known(s?.id) || s.joining) return;
    const current = () => scope === reader && selection === s;
    s.joining = true;
    s.live = s.historyOnly = false;
    s.notice = "Opening child transcript…";
    const query = params(s);
    let invalid = false;
    const fidelity = hasFeature(reader.link, "session_history_fidelity");
    const stream = childReplay(root.id, s.id, () => { if (current() && s.live) paint(); }, () => {
      invalid = true;
      if (!current()) return;
      s.live = false;
      s.notice = "Child replay interrupted. Refresh child agents to rejoin.";
      paint();
      if (!s.joining && retry) void join(s, false);
    }, (frame) => {
      if (!current()) return;
      discover(s, [frame]);
      if (!s.joining) paint();
    }, (info) => {
      if (!current() || s.joining) return;
      const {event, frame, firstDelta} = info;
      if (event === "approval_request") {
        s.liveStep = `approval pending: ${frame.tool_call?.name ?? "tool"}`;
        void syncSelectedHistory(s, reader);
      } else if (event === "approval_end") {
        s.liveStep = frame.data?.decision === "deny" ? "thinking" : "running tool";
        scheduleFastRefresh();
      } else if (event === "tool_start") {
        s.liveStep = formatToolCallStep(frame.tool_call);
        void syncSelectedHistory(s, reader);
      } else if (event === "tool_end") {
        s.liveStep = "thinking";
      } else if (event === "assistant_delta") {
        s.liveStep = "streaming";
        if (firstDelta) void syncSelectedHistory(s, reader);
      } else if (event === "assistant_message") {
        s.liveStep = null;
        void syncSelectedHistory(s, reader);
        scheduleFastRefresh();
      }
    }, {fidelity});
    s.stream = stream;
    s.receiver = stream.receive;
    paint(true);
    try {
      if (storedRoot() || !has(reader.link, "child_run_events", "child_run_events")) {
        if (!has(reader.link, "child_run_history", "child_run_history")) throw {code: -32601};
        const page = await reader.link.rpc.call("child_run_history", query);
        if (!current()) return;
        s.newest = childPage(page, s.id, {terminal: isTerminal((scope?.rows?.get(s.id) ?? nested.get(s.id))?.status), fidelity});
        discover(s, page.messages);
        s.older = null;
        s.historyOnly = true;
        s.notice = storedRoot() ? storedNotice : "Child history snapshot · live replay is unsupported for this connection.";
        return;
      }
      const page = await reader.link.rpc.call("child_run_events", query);
      if (!current()) return;
      if (page.child?.run_id !== s.id || page.child.session_id !== query.session_id) throw new Error("Invalid child target");
      const newest = childPage(page, s.id, {terminal: isTerminal(page.child?.status), fidelity});
      discover(s, page.messages);
      stream.install(page, newest.model);
      if (invalid) throw {code: -32009};
      if (page.child && !scope?.rows?.has(s.id)) {
        const existing = nested.get(s.id);
        if (!existing || !isTerminal(existing.status) || isTerminal(page.child.status)) {
          const {accepts_send: _ignored, ...fact} = page.child;
          nested.set(s.id, existing ? {...existing, ...fact} : fact);
          if (isTerminal(fact.status)) staleNested.delete(s.id);
        }
      }
      const row = scope?.rows?.get(s.id) ?? nested.get(s.id) ?? page.child;
      const lastRowMarker = row ? `${row.status}|${row.last_progress_at ?? ""}|${row.current_step ?? ""}` : "";
      Object.assign(s, {
        newest, older: null, baseline: page.child, lastRowMarker,
        lastValidatorKey: validatorKey(page.history_validator),
        liveStep: null, notice: null, live: true, historyOnly: false,
      });
    } catch (error) {
      if (!current()) return;
      s.receiver = null;
      s.stream = null;
      if (retry && error?.code === -32009) { s.joining = false; return join(s, false); }
      s.notice = readError(error);
    } finally {
      if (current() && (s.receiver === stream.receive || !s.receiver)) s.joining = false;
      if (current()) paint(true);
    }
  }
  async function older() {
    if ($("child-older").getAttribute("aria-disabled") === "true" || $("child-older").disabled) return;
    const s = selection, reader = scope, page = s.older ?? s.newest;
    if (!s || !reader || !page) return;
    s.paging = true;
    paint();
    try {
      const response = await reader.link.rpc.call("child_run_history", {...params(s), before: page.before, history_validator: page.validator});
      if (scope === reader && selection === s && (s.live || s.historyOnly)) {
        s.older = childPage(response, s.id, {hasNewer: true, fidelity: hasFeature(reader.link, "session_history_fidelity")});
        discover(s, response.messages, true);
      }
    } catch (error) {
      if (scope === reader && selection === s) s.notice = error.code === -32009 ?
        "Child history changed. Refresh child agents or return to the latest page." : readError(error);
    } finally { s.paging = false; if (selection === s) paint(true); }
  }
  async function send() {
    const s = selection, owner = root?.owner, value = s?.draft;
    if (!s || !owner || !value || value.pending || value.uncertain || !value.text.trim() ||
        $("child-send").disabled || $("child-compose").hidden) return;
    const text = value.text;
    const revision = value.revision;
    const query = {...params(s), text};
    value.pending = true;
    value.notice = "Sending follow-up…";
    paint();
    try {
      const result = await owner.rpc.call("child_run_send", query);
      if (result?.accepted !== true || result.run_id !== s.id) throw new Error("Unconfirmed send");
      if (value.revision === revision) value.text = "";
      value.queued = true;
      value.notice = "Follow-up queued for this child.";
    } catch (error) {
      // Only errors known to precede delivery release the submission lock.
      value.uncertain = !preDeliveryRefusal.has(error?.code);
      value.notice = value.uncertain ? "Delivery not confirmed. Check the child transcript before unlocking this draft; nothing was resent." :
        error.code === -32005 ? "The child no longer accepts this follow-up. Draft kept." : "Serve refused this follow-up. Draft kept.";
    } finally {
      value.pending = false;
      if (paneOpen() && selection === s) {
        paint();
        if (!$("child-compose").hidden && !draft.disabled && !draft.readOnly) draft.focus();
        void refresh(false);
      }
    }
  }

  $("open-children").onclick = () => open();
  $("child-back-root").onclick = () => {
    const hasPending = (root?.pendingApprovals?.size ?? 0) > 0;
    if (!hasPending) {
      close(true);
      return;
    }
    close(false);
    if (window.matchMedia?.(phoneMedia)?.matches) {
      if ($("open-approvals")?.getAttribute("aria-expanded") !== "true") $("open-approvals")?.click();
    } else {
      $("approval-jump")?.click();
    }
  };
  $("child-back-tree").onclick = () => {
    const priorId = selection?.id;
    clearSelection();
    panel.dataset.narrow = "tree";
    onNavChange?.("children", null);
    paint();
    tree.focus(priorId);
  };
  $("child-refresh").onclick = () => {
    if ($("child-refresh").getAttribute("aria-disabled") === "true") return;
    void refresh();
  };
  $("skip").addEventListener("click", () => close());
  panel.addEventListener("keydown", (ev) => {
    if (ev.key !== "Escape" || ev.defaultPrevented || ev.isComposing || ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
    if (ev.target === draft && draft.value) return;
    ev.preventDefault();
    if (window.matchMedia?.("(max-width: 64rem)")?.matches && panel.dataset.narrow === "detail") {
      const priorId = selection?.id;
      clearSelection();
      panel.dataset.narrow = "tree";
      onNavChange?.("children", null);
      paint();
      tree.focus(priorId);
      return;
    }
    close(true);
  });
  $("child-older").onclick = older;
  $("child-latest").onclick = () => {
    if ($("child-latest").getAttribute("aria-disabled") === "true" || !selection || selection.paging) return;
    selection.older = null;
    paint(true);
  };
  draft.oninput = () => {
    if (!selection) return;
    selection.draft.text = draft.value;
    selection.draft.revision++;
    selection.draft.queued = false;
    paint();
  };
  $("child-compose").onsubmit = (ev) => { ev.preventDefault(); void send(); };
  draft.onkeydown = (ev) => {
    if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey) && !ev.isComposing && ev.keyCode !== 229) {
      ev.preventDefault();
      if (!ev.repeat) void send();
    }
  };
  $("child-clear-uncertain").onclick = () => {
    if (!selection) return;
    Object.assign(selection.draft, {uncertain: false, queued: false, notice: "Draft unlocked. Sending again could duplicate a follow-up."});
    paint();
    if (!$("child-compose").hidden && !draft.disabled && !draft.readOnly) draft.focus();
  };
  return {
    open(opts) { return open(opts); },
    close(focus = false, opts) { close(focus, opts); },
    isOpen() { return paneOpen(); },
    update(next) {
      if (!next || next.id !== root?.id || next.instance !== root?.instance) {
        close(false, {fromHistory: true});
        selection = undefined;
        drafts.clear();
        shownRows = undefined;
        nested.clear();
        staleNested.clear();
        childHints.clear();
        tree.reset();
        panel.dataset.narrow = "tree";
      }
      root = next;
      if (!root || !paneOpen()) return;
      if (unsupported()) { void refresh(false); return; }
      paint();
    },
  };
}

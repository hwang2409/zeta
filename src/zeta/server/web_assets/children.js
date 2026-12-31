import {$, phoneMedia, sessionTitle} from "./transcript.js";
import {childFeatures, childPage, childReplay, childTranscript, isTerminal} from "./child-replay.js";
import {childTree, childName} from "./child-tree.js";

const has = (link, method, feature) => link?.requests.includes(method) && link.features.includes(feature);
const hasFeature = (link, feature) => Boolean(link?.features?.includes(feature));
const note = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };
const countLabel = (n, singular) => `${n} ${n === 1 ? singular : `${singular}s`}`;
const preDeliveryRefusal = new Set([-32601, -32602, -32003, -32004, -32005, -32008, -32012, -32014]);
const dateFormat = new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeStyle: "short"});
const maxBranchRefresh = 16; // open branches read again per refresh
const maxLevelPages = 50; // pages of 100 runs per tree level
const notFoundNotice = "Child run not found.";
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

function validatorKey(validator) {
  return validator ? JSON.stringify([validator.end ?? null, validator.entry_id ?? null, validator.repair_generation ?? null]) : "";
}

function pickRotated(list, limit, cursor) {
  if (!list.length || limit <= 0) return {picked: [], next: cursor};
  const start = cursor % list.length;
  const picked = [...list.slice(start), ...list.slice(0, start)].slice(0, limit);
  return {picked, next: (start + picked.length) % list.length};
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
  const sent = new Map(); // run id -> follow-up texts this tab sent
  const transcript = childTranscript(() => void older(), (text) => Boolean(sent.get(selection?.id)?.has(text)));
  const tree = childTree({select, expand: (id) => void expand(id)});
  let root, scope, selection;
  let pendingChildId = null;
  let childNotFound = false;
  let savedRootScroll = null;
  let fastRefreshTimer;
  let activeBranchCursor = 0;
  let restBranchCursor = 0;
  const drafts = new Map();
  // One tree level per parent run id (null: the root). Kept on screen while a reopened panel reads it again.
  const levels = new Map();
  const paneOpen = () => !panel.hidden;
  const params = (s) => ({session_id: root.id, run_id: s.id});
  const unsupported = () => !root?.catalog?.connected ? "Offline. Connect to read child agents." :
    root.row.in_scope === false ? "The parent is outside this server’s project scope." : "";
  // Not resident here (stored, or owned by another process): serve reads the tree from
  // stored data, read-only; follow-ups need the parent open on this serve.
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
    childNotFound = false;
    if (!paneOpen()) return;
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
  function openAncestors(childId) {
    if (!root?.id || typeof childId !== "string") return;
    const prefix = `${root.id}:`;
    if (!childId.startsWith(prefix)) return;
    const segments = childId.slice(prefix.length).split(":");
    for (let depth = 1; depth < segments.length; depth++) {
      tree.open(prefix + segments.slice(0, depth).join(":"));
    }
  }
  function open({fromHistory = false, childId = null} = {}) {
    if (!root) return false;
    pendingChildId = childId || null;
    if (paneOpen()) {
      // Cached levels can know the run before this reader lists it: refresh selects it then.
      if (childId && scope?.listed && known(childId)) {
        pendingChildId = null;
        openAncestors(childId);
        select(childId, {fromHistory: true});
        tree.show(childId);
      } else if (childId && scope?.listed) {
        void revealPending(scope);
      } else if (!childId) {
        const priorId = selection?.id;
        childNotFound = false;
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
  function rowOf(id) {
    for (const level of levels.values()) {
      const row = level.rows.get(id);
      if (row) return row;
    }
    return undefined;
  }
  const known = rowOf;
  // A lifecycle frame in a child's history names one of its own nested runs: read the tree
  // again soon when that run is new or changed, so the branch shows it.
  function noteNested(s, frames) {
    for (const frame of frames) {
      const row = frame?.child;
      if (!["child_started", "child_progress", "child_ended"].includes(frame?.event) ||
        row?.parent_run_id !== s.id || typeof row.run_id !== "string") continue;
      const listed = levels.get(s.id)?.rows.get(row.run_id);
      const parent = rowOf(s.id);
      if (!listed ? !(parent?.child_count > 0) || levels.has(s.id) : listed.status !== row.status) {
        scheduleFastRefresh();
        return;
      }
    }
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
        noteNested(s, page.messages);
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
    if (!scope?.listed || !known(id)) return;
    childNotFound = false;
    if ($("child-list-status").textContent === notFoundNotice) note("child-list-status", "");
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
  function writeScope(s, row) {
    if (storedRoot()) return ""; // the replay status already says the transcript is read-only
    if (!scope?.listed || !s?.live || !root.catalog?.connected) return "Live child access is required to send.";
    if (root.catalog.role === "observer") return "Observer · read-only. Only the parent owner can send to this child.";
    if (root.authority === "participant") return "Participant · read-only for child follow-ups. Root writes remain available in the parent transcript.";
    if (!has(root.owner, "child_run_send", "child_runs")) return "Only the live parent owner can send follow-ups.";
    if (isTerminal(row?.status) && s.draft.notice === deliveredNotice) return "";
    if (row?.accepts_send !== true) return "This child is not accepting follow-ups now.";
    return "Queues at the child’s next safe point.";
  }
  function paint(reset = false) {
    if (!paneOpen()) return;
    updateBackRoot();
    setActionDisabled($("child-refresh"), Boolean(scope?.manualListing));
    const s = selection;
    const row = rowOf(s?.id) ?? s?.baseline;
    tree.update(levels, s?.id, {approvals: approvalRunIds()});
    detail.hidden = !s;
    $("child-detail-empty").hidden = Boolean(s);
    const emptyPrompt = canFollowUp() ?
      "Select a child run to inspect its transcript and send follow-ups." : "Select a child run to read its transcript.";
    note("child-detail-empty-help", childNotFound ? `${notFoundNotice} ${emptyPrompt}` : emptyPrompt);
    if (!s) return;
    const terminal = isTerminal(row?.status);
    note("child-title", row ? childName(row) : s.id);
    note("child-meta", [s.id, row?.agent_type, row?.model, row?.harness].filter(Boolean).join(" · "));
    const step = terminal ? "" : formatStep(s.liveStep ?? row?.current_step);
    note("child-state", row ? [
      row.status,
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
    const hasEarlier = Boolean((s.live || s.historyOnly && scope?.listed) && page?.before != null);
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
    const canWrite = scope?.listed && s.live && root.catalog?.connected && root.catalog.role === "controller" &&
      has(root.owner, "child_run_send", "child_runs") && row?.accepts_send === true;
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
    if (selection?.id) selection.baseline = rowOf(selection.id) ?? selection.baseline;
    stopReader();
    note("child-list-status", message);
    paint();
  }
  // Every run of one tree level, page by page (bounded). Null when the reader changed.
  async function readLevel(reader, parentId) {
    const rows = new Map();
    let offset = 0, pages = 0;
    do {
      const page = await reader.link.rpc.call("child_run_list", {
        session_id: root.id, ...(parentId === null ? {} : {parent_run_id: parentId}), offset, limit: 100,
      });
      if (scope !== reader) return null;
      if (!Array.isArray(page?.runs) || (page.next_offset != null &&
        (!Number.isSafeInteger(page.next_offset) || page.next_offset <= offset))) throw new Error("Invalid list");
      for (const row of page.runs) {
        if (row.session_id !== root.id || typeof row.run_id !== "string" || !row.run_id ||
          (row.parent_run_id ?? null) !== parentId) throw new Error("Invalid child scope");
        rows.set(row.run_id, row);
      }
      offset = page.next_offset;
      pages++;
    } while (offset != null && pages < maxLevelPages);
    return {rows, status: "ready", partial: offset != null};
  }
  // Read one nested level into the tree; a branch failure stays in that branch.
  async function loadBranch(reader, parentId) {
    const prior = levels.get(parentId);
    if (!prior) levels.set(parentId, {rows: new Map(), status: "loading"});
    paint();
    try {
      const level = await readLevel(reader, parentId);
      if (!level) return false;
      levels.set(parentId, level);
      return true;
    } catch (error) {
      if (scope !== reader) return false;
      levels.set(parentId, error?.code === -32012 ? {rows: new Map(), status: "missing"} :
        {rows: prior?.rows ?? new Map(), status: "error", error: readError(error)});
      return false;
    } finally {
      if (scope === reader) paint();
    }
  }
  async function expand(id) {
    const reader = scope;
    if (!reader?.listed || levels.get(id)?.status === "ready" || levels.get(id)?.status === "loading") return;
    await loadBranch(reader, id);
  }
  // A deep link to a run not shown yet: read each ancestor branch in turn, then select it.
  async function revealPending(reader) {
    const target = pendingChildId;
    if (!target || scope !== reader) return;
    const prefix = `${root.id}:`;
    const segments = target.startsWith(prefix) ? target.slice(prefix.length).split(":") : [];
    let found = segments.length > 0 && segments.every((part) => /^[1-9][0-9]*$/.test(part));
    for (let depth = 1; found && depth < segments.length; depth++) {
      const parentId = prefix + segments.slice(0, depth).join(":");
      if (!rowOf(parentId)) { found = false; break; }
      tree.open(parentId);
      if (levels.get(parentId)?.status !== "ready" && !await loadBranch(reader, parentId)) {
        if (scope !== reader) return;
        found = false;
      }
    }
    if (scope !== reader || pendingChildId !== target) return;
    pendingChildId = null;
    if (found && known(target)) {
      openAncestors(target);
      select(target, {fromHistory: true});
      tree.show(target);
      return;
    }
    childNotFound = true;
    clearSelection();
    note("child-list-status", notFoundNotice);
    panel.dataset.narrow = "tree";
    onNavChange?.("children", null, {replace: true}); // the tree stays; the link drops the missing run
    paint();
    const statusEl = $("child-list-status");
    if (statusEl?.offsetHeight) statusEl.scrollIntoView({block: "nearest"});
  }
  function branchHasNonTerminal(id) {
    const row = rowOf(id);
    if (row && !isTerminal(row.status)) return true;
    const level = levels.get(id);
    if (!level) return false;
    for (const child of level.rows.values()) {
      if (!isTerminal(child.status)) return true;
    }
    return false;
  }
  function selectRefreshBranches() {
    const branches = tree.openBranches();
    const isAncestor = (id) => Boolean(selection?.id?.startsWith(`${id}:`));
    const unloaded = [], ancestors = [], active = [], rest = [];
    for (const id of branches) {
      const level = levels.get(id);
      if (!level || level.status === "loading") unloaded.push(id);
      else if (isAncestor(id)) ancestors.push(id);
      else if (branchHasNonTerminal(id)) active.push(id);
      else rest.push(id);
    }
    unloaded.sort((a, b) => Number(isAncestor(b)) - Number(isAncestor(a)));
    const batch = [...unloaded, ...ancestors].slice(0, maxBranchRefresh);
    const activePick = pickRotated(active, maxBranchRefresh - batch.length, activeBranchCursor);
    activeBranchCursor = activePick.next;
    batch.push(...activePick.picked);
    const restPick = pickRotated(rest, maxBranchRefresh - batch.length, restBranchCursor);
    restBranchCursor = restPick.next;
    batch.push(...restPick.picked);
    return batch;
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
        childNotFound = false;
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
      const top = await readLevel(reader, null);
      if (!top) return;
      levels.set(null, top);
      reader.listed = true;
      // Open branches read again: unloaded first, then selection ancestors and active branches,
      // then round-robin through the rest, bounded to maxBranchRefresh per refresh.
      for (const id of selectRefreshBranches()) {
        await loadBranch(reader, id);
        if (scope !== reader) return;
      }
      for (const id of [...levels.keys()]) {
        if (id !== null && !rowOf(id)) levels.delete(id); // a branch whose run left the tree
      }
      if (scope !== reader) return;
      if (selection) {
        const latestRow = rowOf(selection.id);
        if (latestRow) {
          const marker = `${latestRow.status}|${latestRow.last_progress_at ?? ""}|${latestRow.current_step ?? ""}`;
          if (isTerminal(latestRow.status) || marker !== selection.lastRowMarker) {
            selection.liveStep = null;
            selection.lastRowMarker = marker;
          }
        }
      }
      const listStatus = $("child-list-status").textContent;
      if (!(listStatus === notFoundNotice && !manual)) {
        note("child-list-status", top.rows.size ? (top.partial ? `First ${top.rows.size.toLocaleString()} child runs shown.` : "") :
          "No child runs under this parent.");
      }
      if (pendingChildId && known(pendingChildId)) {
        const targetId = pendingChildId;
        pendingChildId = null;
        select(targetId, {fromHistory: true});
        tree.show(targetId);
      } else if (pendingChildId) {
        await revealPending(reader);
        if (scope !== reader) return;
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
    if (!reader?.listed || !known(s?.id) || s.joining) return;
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
      noteNested(s, [frame]);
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
        s.newest = childPage(page, s.id, {terminal: isTerminal(rowOf(s.id)?.status), fidelity});
        noteNested(s, page.messages);
        s.older = null;
        s.historyOnly = true;
        s.notice = storedRoot() ? storedNotice : "Child history snapshot · live replay is unsupported for this connection.";
        return;
      }
      const page = await reader.link.rpc.call("child_run_events", query);
      if (!current()) return;
      if (page.child?.run_id !== s.id || page.child.session_id !== query.session_id) throw new Error("Invalid child target");
      const newest = childPage(page, s.id, {terminal: isTerminal(page.child?.status), fidelity});
      noteNested(s, page.messages);
      stream.install(page, newest.model);
      if (invalid) throw {code: -32009};
      const row = rowOf(s.id) ?? page.child;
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
    // Recorded before the call: the child transcript can show the text before the reply.
    const mine = sent.get(s.id) ?? new Set();
    const already = mine.has(text);
    sent.set(s.id, mine.add(text));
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
      if (!value.uncertain && !already) mine.delete(text);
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
  const applyFilter = () => tree.setFilter({text: $("child-filter").value.trim(), state: $("child-state-filter").value});
  $("child-filter").addEventListener("input", applyFilter);
  $("child-state-filter").addEventListener("change", applyFilter);
  $("child-sort")?.addEventListener("change", () => tree.setSort($("child-sort").value));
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
        sent.clear();
        levels.clear();
        activeBranchCursor = 0;
        restBranchCursor = 0;
        tree.reset();
        childNotFound = false;
        if ($("child-sort")) $("child-sort").value = "order";
        panel.dataset.narrow = "tree";
      }
      root = next;
      if (!root || !paneOpen()) return;
      if (unsupported()) { void refresh(false); return; }
      paint();
    },
  };
}

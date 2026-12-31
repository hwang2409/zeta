import {$} from "./transcript.js";
import {childFeatures, childPage, childReplay, childTranscript} from "./child-replay.js";
import {childTree, childName} from "./child-tree.js";

const has = (link, method, feature) => link?.requests.includes(method) && link.features.includes(feature);
const note = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };
const preDeliveryRefusal = new Set([-32601, -32602, -32003, -32004, -32005, -32008, -32012, -32014]);
const readError = (error) => ({
  [-32001]: "No observer slot for this root. Close another view and refresh.",
  [-32003]: "This observer connection cannot access the selected root on this serve.",
  [-32008]: "Child access is unsupported for this role or scope.",
  [-32012]: "This run is no longer available under the selected root.",
  [-32014]: "The parent is changing owners. Refresh child agents to retry.",
  [-32601]: "This server does not support child reads for this role.",
}[error?.code] ?? "Could not read child agents. Refresh child agents to retry.");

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

export function childrenView() {
  const panel = $("children"), draft = $("child-draft"), detail = $("child-detail");
  const transcript = childTranscript();
  const tree = childTree(select);
  let root, scope, selection;
  let savedRootScroll = null;
  const drafts = new Map();
  const nested = new Map();
  const paneOpen = () => !panel.hidden;
  const params = (s) => ({session_id: root.id, run_id: s.id});
  const unsupported = () => !root?.catalog?.connected ? "Offline. Connect to read child agents." :
    root.row.in_scope === false ? "The parent is outside this server’s project scope." :
    !(root.live || root.row.resident === true) ? "Child reads require a parent resident on this serve. Stored and other-process parents are unsupported." : "";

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
    prior?.link.rpc.close();
    if (selection) { selection.receiver = null; selection.stream = null; selection.live = false; selection.joining = false; selection.paging = false; }
  }
  function close(focus = false) {
    if (!paneOpen()) return;
    panel.hidden = true;
    $("transcript").classList.remove("child-view-open");
    if (savedRootScroll != null) {
      $("transcript-scroll").scrollTop = savedRootScroll;
      savedRootScroll = null;
    }
    stopReader();
    if (focus) $("open-children").focus();
  }
  function open() {
    if (!root) return;
    savedRootScroll = $("transcript-scroll").scrollTop;
    $("transcript").classList.add("child-view-open");
    panel.hidden = false;
    note("children-root", [`Parent: ${root.name || "Untitled session"}`, root.id].filter(Boolean).join(" · "));
    $("children-title").focus();
    void refresh();
  }
  const known = (id) => scope?.rows?.get(id) ?? nested.get(id);
  function discover(s, rows, older = false) {
    for (const frame of rows) {
      const row = frame?.child;
      if (!["child_started", "child_progress", "child_ended"].includes(frame?.event) ||
        frame.session_id !== root.id || row?.session_id !== root.id || row.parent_run_id !== s.id ||
        row.run_id !== frame.run_id || typeof row.run_id !== "string" || !row.run_id.startsWith(`${s.id}:`) ||
        row.run_id.slice(s.id.length + 1).includes(":")) continue;
      if (older && nested.has(row.run_id) || nested.size >= 1000 && !nested.has(row.run_id)) continue;
      const {accepts_send: _ignored, ...fact} = row;
      nested.set(row.run_id, fact); // Lifecycle rows are never write authority.
    }
  }
  function select(id) {
    if (!scope?.rows || !known(id)) return;
    if (selection?.id !== id) {
      if (!drafts.has(id)) drafts.set(id, {text: "", revision: 0, notice: "", pending: false, uncertain: false});
      selection = {id, draft: drafts.get(id)};
      panel.dataset.narrow = "detail";
      paint(true);
      void join();
    } else {
      panel.dataset.narrow = "detail";
    }
    $("child-title").focus();
  }
  function writeScope(s) {
    if (!scope?.rows || !s?.live || !root.catalog?.connected) return "Live child access is required to send.";
    if (root.catalog.role === "observer") return "Observer · read-only. Only the parent owner can send to this child.";
    if (root.authority === "participant") return "Participant · read-only for child follow-ups. Root writes remain available in the parent transcript.";
    if (!has(root.owner, "child_run_send", "child_runs")) return "Only the live parent owner can send follow-ups.";
    if (scope.rows.get(s.id)?.accepts_send !== true) return "This child is not accepting follow-ups now.";
    return "Queues at the child’s next safe point.";
  }
  function paint(reset = false) {
    if (!paneOpen()) return;
    setActionDisabled($("child-refresh"), Boolean(scope?.manualListing));
    const s = selection, row = scope?.rows?.get(s?.id) ?? s?.baseline ?? nested.get(s?.id);
    tree.update(scope?.rows, nested, s?.id);
    detail.hidden = !s;
    if (!s) return;
    note("child-title", row ? childName(row) : s.id);
    note("child-meta", [s.id, row?.agent_type, row?.model, row?.harness].filter(Boolean).join(" · "));
    note("child-state", row ? [scope?.rows?.has(s.id) ? row.status : `Last known: ${row.status}`,
      row.current_step, Number.isInteger(row.turns_used) && `${row.turns_used} turns`,
      Number.isInteger(row.tool_count) && `${row.tool_count} tools`].filter(Boolean).join(" · ") : "Child status unavailable");
    const waitingApproval = Boolean(s.live && s.stream?.hasPendingApprovals());
    note("child-replay-status", s.notice ?? (s.live ?
      (waitingApproval ? "Live child transcript · approval waiting in Parent transcript" : "Live child transcript") :
      "Child transcript not connected."));
    const page = s.older ?? s.newest;
    note("child-position", s.older ? "Earlier child history" : page?.model.trimmed ? "Recent child history · preview limited" : page ? "Newest child history" : "");
    setActionDisabled($("child-older"), !(s.live || s.historyOnly && scope?.rows) || s.paging || page?.before == null);
    setActionDisabled($("child-latest"), !s.newest || s.paging);
    transcript(page?.model, s.joining ? "Opening child transcript…" : page ? "No messages on this page." : "No child transcript loaded.", reset);
    const why = writeScope(s);
    const canWrite = scope?.rows && s.live && root.catalog?.connected && root.catalog.role === "controller" &&
      has(root.owner, "child_run_send", "child_runs") && scope.rows.get(s.id)?.accepts_send === true;
    $("child-compose").hidden = !canWrite && !s.draft.text && !s.draft.notice;
    draft.readOnly = !canWrite || Boolean(s.draft.pending || s.draft.uncertain);
    if (draft.value !== s.draft.text) draft.value = s.draft.text;
    $("child-send").disabled = draft.readOnly || !draft.value.trim();
    $("child-clear-uncertain").hidden = !s.draft.uncertain;
    note("child-send-scope", why);
    note("child-send-status", s.draft.notice);
  }
  function lost(reader, message) {
    if (scope !== reader) return;
    if (selection?.id) selection.baseline = reader.rows?.get(selection.id) ?? selection.baseline;
    stopReader();
    note("child-list-status", message);
    paint();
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
        }
        offset = page.next_offset;
      } while (offset != null && offset < 1000);
      reader.rows = rows;
      note("child-list-status", rows.size ? (offset != null ? "First 1,000 listed runs shown." :
        "Open a run to discover its nested children.") : "No child runs under this parent.");
      if (selection && !known(selection.id)) {
        selection.live = false;
        selection.receiver = null;
        selection.stream = null;
        selection.notice = "This child is not in the current run list.";
      } else if (manual && selection) void join();
      paint();
      reader.timer = setTimeout(() => void refresh(false), 5000);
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
    });
    s.stream = stream;
    s.receiver = stream.receive;
    paint(true);
    try {
      if (!has(reader.link, "child_run_events", "child_run_events")) {
        if (!has(reader.link, "child_run_history", "child_run_history")) throw {code: -32601};
        const page = await reader.link.rpc.call("child_run_history", query);
        if (!current()) return;
        s.newest = childPage(page, s.id);
        discover(s, page.messages);
        s.older = null;
        s.historyOnly = true;
        s.notice = "Child history snapshot · live replay is unsupported for this connection.";
        return;
      }
      const page = await reader.link.rpc.call("child_run_events", query);
      if (!current()) return;
      if (page.child?.run_id !== s.id || page.child.session_id !== query.session_id) throw new Error("Invalid child target");
      const newest = childPage(page, s.id);
      discover(s, page.messages);
      stream.install(page, newest.model);
      if (invalid) throw {code: -32009};
      Object.assign(s, {newest, older: null, baseline: page.child, notice: null, live: true, historyOnly: false});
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
        s.older = childPage(response, s.id);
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

  $("open-children").onclick = open;
  $("child-back-root").onclick = () => close(true);
  $("child-back-tree").onclick = () => { panel.dataset.narrow = "tree"; tree.focus(selection?.id); };
  $("child-refresh").onclick = () => {
    if ($("child-refresh").getAttribute("aria-disabled") === "true") return;
    void refresh();
  };
  $("skip").addEventListener("click", () => close());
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
    Object.assign(selection.draft, {uncertain: false, notice: "Draft unlocked. Sending again could duplicate a follow-up."});
    paint();
    if (!$("child-compose").hidden && !draft.disabled && !draft.readOnly) draft.focus();
  };
  return {
    close() { close(false); },
    update(next) {
      if (!next || next.id !== root?.id || next.instance !== root?.instance) {
        close();
        selection = undefined;
        drafts.clear();
        nested.clear();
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

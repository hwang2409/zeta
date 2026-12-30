import {projection, replay} from "./replay.js";
import {$, transcriptView} from "./transcript.js";
import {deliveries} from "./delivery.js";
import {approvalView} from "./approvals.js";

export const workFeatures = ["session_replay_seq", "in_flight_replay", "session_history_read_v1",
  "shared_session_interaction", "assistant_reset", "approval_reconnect", "turn_reconnect", "approval_history",
  "served_turn_end", "delivery_id", "delivery_session_guard", "user_message_delivery_id"];

const joinMethod = "session_history_and_subscribe";
const sharedMethod = "session_interaction_join";
const resident = (s) => s.row.resident === true;
const stored = (s) => s.row.in_scope === true && !resident(s);
const has = (link, method, ...features) => link?.requests.includes(method) &&
  features.every((name) => link.features.includes(name));
const canReplay = (link) => has(link, joinMethod, "session_replay_seq", "in_flight_replay");
const reclaimable = (link) => link?.features.includes("approval_reconnect") && link.features.includes("turn_reconnect");
const failed = (error) => ({
  [-32014]: "Another controller owns this session. Refresh the list and select it again.",
  [-32004]: "This session is busy or already owned. Wait, then try the action again.",
  [-32005]: "Serve could not open the session. Check its provider setup and storage on the host.",
  [-32009]: "The transcript changed during the read. Reload the transcript to start again.",
}[error.code] ?? "The operation could not be confirmed. Reload the transcript or refresh the session list.");

export function workspace(catalogChanged, accessChanged) {
  const view = transcriptView();
  const delivery = deliveries(paint);
  let catalog;
  let selected;
  let link;
  let receiver;
  let busy = false;
  let lockDone;
  let generation = 0;
  let joinSeq = 0;
  let reclaimTimer;
  let participantTimer;
  const reclaimMaxTries = 6;
  const cancelReclaim = () => {
    clearTimeout(reclaimTimer);
    reclaimTimer = undefined;
  };
  const cancelParticipantCheck = () => {
    clearTimeout(participantTimer);
    participantTimer = undefined;
  };
  const active = (s) => selected === s;
  const controller = () => catalog?.role === "controller";
  const close = () => {
    cancelParticipantCheck();
    const prior = link;
    link = receiver = undefined;
    prior?.rpc.close();
  };
  function action(s) {
    if (!controller() || !s || !canReplay(catalog) || !reclaimable(catalog) || s.authority) return null;
    if (resident(s) && !s.interrupted && has(catalog, sharedMethod, "shared_session_interaction")) return ["Join live work", "participant"];
    if ((s.interrupted || (stored(s) && s.row.in_use === false)) && has(catalog, "resume")) return ["Resume session", "owner"];
    return null;
  }
  const approvals = approvalView(async (root, source) => {
    const seen = joinSeq;
    while (busy && lockDone && selected === root && link === source) await lockDone;
    if (selected !== root || link !== source || !root.authority) return;
    if (joinSeq !== seen && root.live) return;
    await lock(root, () => join(root, source, root.authority));
  });
  function paint(reset = false) {
    $("new-session").hidden = !controller() || !has(catalog, "new_session") || !canReplay(catalog) || !reclaimable(catalog);
    $("new-session").disabled = busy;
    const s = selected;
    const write = Boolean(!busy && s?.live && s.authority && link && reclaimable(link));
    const actionable = write && !s?.stopping;
    accessChanged(actionable && s.authority === "owner" ? {id: s.session_id, project: s.project_id,
      link, idle: s.turn === "idle"} : null);
    approvals({root: s, link, writable: actionable, readOnly: Boolean(s?.live && !s.authority),
      pending: s?.live ? s.pendingApprovals : null, truncated: s?.live && s.approvalsTruncated});
    if (!s) return;
    const next = action(s);
    const value = s.session_id && (controller() || s.draft) ? (s.draft ??= delivery.draft(s.session_id)) : null;
    const canDeliver = write && has(link, "send", "delivery_id", "delivery_session_guard");
    const running = ["running", "tool"].includes(s.turn);
    const blocked = Boolean(value?.pending && (s.authority === "owner" || value.pending.state !== "uncertain"));
    const canSubmit = Boolean(canDeliver && value?.text.trim() && !blocked);
    $("access").textContent = s.live ? ({owner: "Live · owner", participant: "Live · participant"}[s.authority] ?? "Live · read-only") :
      s.interrupted ? "Interrupted" : s.mode === "stored" ? "Stored · read-only" : "No live access";
    $("acquire").hidden = !next;
    $("acquire").disabled = busy;
    if (next) $("acquire").textContent = next[0];
    $("reload-history").hidden = !catalog || !s.session_id || busy || s.interrupted;
    $("session-status").textContent = s.note || (s.live ? `${running ? (s.turn === "tool" ? "Tool running" : "Turn running") : "Ready"}${s.approvals ? ` · ${s.approvals} ${s.approvals === 1 ? "approval" : "approvals"} waiting` : ""}` : "");
    $("history-position").textContent = s.older ? `History · ${s.cursors.length} ${s.cursors.length === 1 ? "page" : "pages"} back` :
      s.model?.trimmed ? "Recent window · reload to recover omitted entries" : "Newest page";
    $("transcript-nav").hidden = !s.model;
    $("older").disabled = busy || s.next == null || (s.mode === "live" && (!s.live || !has(link, "session_history"))) || s.cursors.length >= 128;
    $("newer").disabled = busy || !s.older;
    $("latest").disabled = !s.model;
    $("composer").hidden = !value || !(s.authority || s.interrupted || value.text || value.pending);
    if (value && $("draft").value !== value.text) $("draft").value = value.text;
    $("send").disabled = !canSubmit || running;
    $("steer").disabled = !canSubmit || !running || !has(link, "steer");
    $("stop").disabled = !write || !running || !has(link, "abort") || s.stopping;
    $("check-delivery").hidden = !write || s.authority !== "owner" || !has(link, "delivery_status", "delivery_id") ||
      value?.pending?.state !== "uncertain";
    $("delivery-status").textContent = value?.notice || (write && !canDeliver ? "This server did not negotiate guarded delivery. Update zeta to send." : "");
    view.update(s.older ?? s.model, s.model ? "No messages on this page." : s.note || "No transcript loaded.", reset);
  }
  function initialize(row, note) {
    cancelReclaim();
    close();
    generation++;
    receiver = undefined;
    selected = {row, ...row, note, cursors: [], eventRevision: 0};
    view.show(selected);
    catalogChanged();
    paint(true);
    $("session-title").focus();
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
  function setPage(s, response, mode) {
    if (!Array.isArray(response?.messages)) throw new Error("Invalid history page");
    const model = projection();
    for (const row of response.messages) model.message(row);
    const next = mode === "live" ? response.next_before : response.next_cursor;
    return {model, next, validator: response.history_validator};
  }
  async function readStored(s, cursor) {
    const connection = catalog;
    const response = await connection.rpc.call("session_history_read", {session_id: s.session_id,
      limit: 48, max_bytes: 524288, ...(cursor != null && {cursor})});
    if (catalog !== connection) throw new Error("Catalog changed");
    return response;
  }
  async function read(s) {
    if (resident(s) && canReplay(catalog)) return connect(s, "reader");
    if (!stored(s) || !has(catalog, "session_history_read", "session_history_read_v1")) {
      s.note = s.row.in_scope === false ? "This session is outside this server’s project scope." :
        "History is unavailable with this connection. Check the session’s scope or refresh the list.";
      return;
    }
    const response = await readStored(s);
    if (!active(s)) return;
    Object.assign(s, setPage(s, response, "stored"), {mode: "stored", newest: response.next_cursor, cursors: [], older: null,
      note: s.row.in_use ? "Owned by another process. This is a stored snapshot, not a live feed." :
        action(s) ? "Stored history. Resume to work here." : "Stored snapshot. This connection is read-only."});
    paint(true);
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
      Object.assign(s, setPage(s, page, "live"), {newest: page.next_before});
      paint();
    }
    await reconcileIdlePages(s, target, record, revision, epoch, page);
  }
  async function join(s, target, kind, retry = true) {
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
      if (!frame.agent_instance_id && !frame.delegated) {
        if (["agent_start", "turn_start"].includes(frame.event)) { s.turn = "running"; cancelParticipantCheck(); }
        if (["agent_end", "turn_aborted", "served_turn_end"].includes(frame.event)) s.turn = "idle";
        if (frame.event === "tool_start") { s.turn = "tool"; cancelParticipantCheck(); }
        if (frame.event === "tool_end" && s.turn === "tool") s.turn = "running";
        if (frame.event === "user_message" && frame.mode === "send") { s.turn = "running"; cancelParticipantCheck(); }
        delivery.event(id, frame);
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
      paint();
    });
    receiver = feed.receive;
    let page;
    try { page = await target.rpc.call(kind === "participant" ? sharedMethod : joinMethod, {session_id: id}); }
    catch (error) {
      if (receiver === feed.receive) receiver = undefined;
      if (retry && error.code === -32009 && active(s) && link === target) return join(s, target, kind, false);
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
    Object.assign(s, setPage(s, page, "live"), {turn: page.status.state, mode: "live", newest: page.next_before,
      older: null, cursors: [], note: "", interrupted: false});
    feed.install(page);
    if (invalid) {
      if (receiver === feed.receive) receiver = undefined;
      if (retry) return join(s, target, kind, false);
      throw new Error("Lost replay baseline");
    }
    installed = true;
    s.live = true;
    joinSeq++;
    s.pendingApprovals = feed.pendingApprovals;
    s.approvals = s.pendingApprovals.size;
    s.approvalsTruncated = page.status.pending_approvals_truncated === true;
    s.authority = kind === "reader" ? null : kind;
    paint(true);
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
        s.note = reason === "session_replaced" ? "The live session changed. Refresh the list to see its current owner." : failed(error);
        if (kind !== "owner") s.authority = null;
      }
    });
  }
  async function connect(s, kind, method, reclaim) {
    const connection = catalog;
    close();
    s.live = false;
    const target = connection.open((closed) => lost(s, closed, kind), (frame, source) => {
      if (link === source && active(s)) receiver?.(frame);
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
      const result = await target.rpc.call(method, method === "resume" ? {session_id: s.session_id} : {});
      if (!active(s) || link !== target) return;
      if (typeof result?.session?.session_id !== "string" || (s.session_id && s.session_id !== result.session.session_id)) throw new Error("Unexpected acquired root");
      Object.assign(s, result.session);
      s.row = {...s.row, ...result.session, resident: true};
      s.authority = "owner";
      view.show(s);
      catalogChanged(true);
    }
    await join(s, target, kind);
  }
  function scheduleReclaim(s, instance, attempt = 0) {
    cancelReclaim();
    const epoch = generation;
    const delay = Math.min(5000, 300 * 2 ** attempt);
    reclaimTimer = setTimeout(() => {
      reclaimTimer = undefined;
      if (epoch !== generation || !active(s) || link || !catalog || !s.interrupted || busy) return;
      void lock(s, async () => {
        s.note = "Reconnecting to the resident session…";
        paint();
        try { await connect(s, "owner", null, {id: s.session_id, instance}); }
        catch (error) {
          if (epoch === generation && active(s)) { close(); s.live = false; }
          if (error?.upgrade && attempt + 1 < reclaimMaxTries && epoch === generation && active(s) && catalog && s.interrupted) {
            s.note = "Reconnecting to the resident session…";
            scheduleReclaim(s, instance, attempt + 1);
          } else {
            s.note = "Could not reclaim this session. Resume to reopen it explicitly.";
          }
        }
      });
    }, delay);
  }
  function lost(s, target, kind) {
    if (!active(s) || target !== link) return;
    close();
    s.live = false;
    s.note = "Connection lost. Writes are disabled.";
    if (s.authority !== "owner" || kind !== "owner") {
      s.authority = null;
      paint();
      return;
    }
    s.interrupted = true;
    s.authority = null;
    if (!reclaimable(target) || !catalog) { paint(); return; }
    // A close rejects in-flight requests first; let their handlers mark uncertainty.
    scheduleReclaim(s, target.instance, 0);
    paint();
  }
  function acquire(s, kind, method) {
    cancelReclaim();
    void lock(s, async () => {
      s.note = method === "new_session" ? "Opening a new session…" : "Acquiring the selected session…";
      paint();
      try { await connect(s, kind, method); }
      catch (error) {
        if (active(s)) close();
        s.live = false;
        s.interrupted ||= s.authority === "owner";
        s.authority = null;
        throw error;
      }
    });
  }
  async function older(s) {
    if (s.next == null || (s.mode === "live" && (!s.live || !has(link, "session_history")))) return;
    const target = link;
    const cursor = s.next;
    const response = s.mode === "stored" ? await readStored(s, cursor) : await target.rpc.call("session_history", {
      session_id: s.session_id, before: cursor, history_validator: s.validator,
    });
    if (!active(s) || (s.mode === "live" && (!s.live || link !== target))) return;
    const page = setPage(s, response, s.mode);
    s.cursors.push(cursor); // Keep cursors, not previous pages.
    s.older = page.model;
    s.next = page.next;
    if (s.mode === "live" && s.authority !== "owner" && s.draft?.pending?.state === "uncertain") {
      delivery.reconcile(s.session_id, response.messages, {checkPending: true, idle: false});
    }
    paint(true);
  }
  $("older").onclick = () => { const s = selected; void lock(s, () => older(s)); };
  $("newer").onclick = () => {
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
    s.next = s.newest;
    paint(true);
    view.latest();
  }
  $("latest").onclick = () => { if (selected && !busy) latest(selected); };
  $("reload-history").onclick = () => {
    const s = selected;
    void lock(s, () => s.authority && link ? join(s, link, s.authority) : read(s));
  };
  $("back-sessions").onclick = () => view.catalog();
  $("new-session").onclick = () => {
    if (busy || !catalog) return;
    acquire(initialize({name: "New session"}, "Opening a new session…"), "owner", "new_session");
  };
  $("acquire").onclick = () => {
    const s = selected;
    const next = action(s);
    if (next) acquire(s, next[1], next[1] === "owner" ? "resume" : null);
  };
  const targetDelivery = () => ({id: selected.session_id, rpc: link.rpc, owner: selected.authority === "owner"});
  $("draft").oninput = () => {
    const value = selected?.draft;
    if (!value) return;
    value.text = $("draft").value;
    value.revision++;
    paint();
  };
  function submit(method) {
    if ($(method).disabled || $("composer").hidden) return;
    const s = selected;
    s.note = "";
    if (method === "send") s.turn = "running";
    const source = link;
    void delivery.submit(targetDelivery(), s.draft, method).then(async () => {
      if (!active(s) || link !== source || !s.live || !has(source, "status")) return;
      try {
        const revision = s.eventRevision;
        const status = await source.rpc.call("status", {session_id: s.session_id});
        if (active(s) && link === source && s.live && s.eventRevision === revision && ["idle", "tool", "running"].includes(status?.state)) {
          s.turn = status.state;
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
      if (!event.repeat) submit("send");
    }
  };
  $("steer").onclick = () => submit("steer");
  $("check-delivery").onclick = () => {
    if (!$("check-delivery").hidden) void delivery.check(targetDelivery(), selected.draft);
  };
  $("stop").onclick = async () => {
    if ($("stop").disabled) return;
    const s = selected;
    const source = link;
    s.stopping = true;
    paint();
    try {
      const result = await source.rpc.call("abort", {});
      if (active(s) && link === source) {
        if (result?.aborted) s.turn = "idle";
        s.note = result?.aborted ? "Turn stopped." : "No running turn to stop.";
      }
    } catch {
      if (active(s) && link === source) s.note = "Stop was not confirmed. Check the live turn state.";
    } finally {
      s.stopping = false;
      if (active(s)) paint();
    }
  };
  return {
    get id() { return selected?.session_id; },
    get busy() { return busy; },
    attach(state) { catalog = state; paint(); },
    offline() {
      catalog = undefined;
      cancelReclaim();
      generation++;
      busy = false;
      lockDone = undefined;
      close();
      if (selected) {
        selected.interrupted ||= selected.authority === "owner";
        selected.live = false;
        selected.authority = null;
        selected.note = "Offline. Connect to read or resume this session.";
      }
      paint();
    },
    select(row) {
      if (!catalog || busy) return;
      if (row.session_id === selected?.session_id) {
        selected.row = row;
        view.show(selected);
        $("session-title").focus();
        if (!selected.live && !selected.interrupted) void lock(selected, () => read(selected));
        return;
      }
      const s = initialize(row, "Loading transcript…");
      void lock(s, () => read(s));
    },
  };
}

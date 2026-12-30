import {projection, replay} from "./replay.js";
import {$, transcriptView} from "./transcript.js";
import {deliveries} from "./delivery.js";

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
const failed = (error) => {
  if (error?.reason === "session_mismatch") {
    return "This live session has no connected owner right now. Reclaim session to take control, or refresh the list.";
  }
  return ({
    [-32014]: "Another controller owns this session. Refresh the list and select it again.",
    [-32003]: "This session is no longer live. Refresh the session list to reopen it.",
    [-32004]: "This session is busy or already owned. Wait, then try the action again.",
    [-32005]: "Serve could not open the session. Check its provider setup and storage on the host.",
    [-32009]: "The transcript changed during the read. Reload the transcript to start again.",
  }[error.code] ?? "The operation could not be confirmed. Reload the transcript or refresh the session list.");
};

export function workspace(catalogChanged, sessionLinkChanged) {
  const view = transcriptView();
  const delivery = deliveries(paint);
  const readingPositions = new Map();
  const maxSavedPositions = 32;
  let catalog;
  let selected;
  let link;
  let receiver;
  let busy = false;
  let generation = 0;
  let reclaimTimer;
  let participantTimer;
  const reclaimMaxTries = 6;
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
  function saveReading(s) {
    if (!s?.session_id || !s.model) return;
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
    const prior = link;
    link = receiver = undefined;
    prior?.rpc.close();
  };
  function action(s) {
    if (!controller() || !s || !canReplay(catalog) || !reclaimable(catalog) || s.authority) return null;
    if (s.reclaiming) return null;
    if (s.reclaimable && resident(s) && !s.interrupted) return ["Reclaim session", "reclaim"];
    if (resident(s) && !s.interrupted && has(catalog, sharedMethod, "shared_session_interaction")) return ["Join live work", "participant"];
    if ((s.interrupted || (stored(s) && s.row.in_use === false)) && has(catalog, "resume")) return ["Resume session", "owner"];
    return null;
  }
  function paint(reset = false, anchor = null) {
    $("new-session").hidden = !controller() || !has(catalog, "new_session") || !canReplay(catalog) || !reclaimable(catalog);
    $("new-session").setAttribute("aria-disabled", String(busy));
    notifyLink();
    const s = selected;
    if (!s) return;
    const next = action(s);
    const value = s.session_id && (controller() || s.draft) ? (s.draft ??= delivery.draft(s.session_id)) : null;
    const write = Boolean(!busy && s.live && s.authority && link && reclaimable(link));
    const canDeliver = write && has(link, "send", "delivery_id", "delivery_session_guard");
    const running = ["running", "tool"].includes(s.turn);
    const blocked = Boolean(value?.pending && (s.authority === "owner" || value.pending.state !== "uncertain"));
    const canSubmit = Boolean(canDeliver && value?.text.trim() && !blocked);
    const canLiveHistory = Boolean(s.mode === "live" && s.live && has(link, "session_history"));
    const canOlder = Boolean(!busy && s.cursors.length < 128 &&
      (s.mode === "live" ? (canLiveHistory && (s.next != null || (!s.older && s.model?.trimmed))) : s.next != null));
    const canNewer = Boolean(!busy && s.older);
    const canStop = Boolean(write && running && has(link, "abort") && !s.stopping);
    $("access").textContent = s.live ? ({owner: "Live · owner", participant: "Live · participant"}[s.authority] ?? "Live · read-only") :
      s.interrupted ? "Interrupted" : s.mode === "stored" ? "Stored · read-only" : "No live access";
    $("acquire").hidden = !next;
    $("acquire").setAttribute("aria-disabled", String(busy));
    if (next) $("acquire").textContent = next[0];
    $("reload-history").hidden = !catalog || !s.session_id || s.interrupted;
    $("reload-history").setAttribute("aria-disabled", String(busy));
    $("session-status").textContent = s.note || (s.live ? `${running ? (s.turn === "tool" ? "Tool running" : "Turn running") : "Ready"}${s.approvals ? ` · ${s.approvals} ${s.approvals === 1 ? "approval" : "approvals"} waiting · approve in the zeta TUI` : ""}` : "");
    $("history-position").textContent = s.older ? `History · ${s.cursors.length} ${s.cursors.length === 1 ? "page" : "pages"} back` :
      s.model?.trimmed ? (canLiveHistory ? "Recent window · use Older for earlier entries" : "Recent window · older entries omitted") : "Newest page";
    $("transcript-nav").hidden = !s.model;
    $("older").setAttribute("aria-disabled", String(!canOlder));
    $("newer").setAttribute("aria-disabled", String(!canNewer));
    $("latest").setAttribute("aria-disabled", String(busy || !s.model));
    $("composer").hidden = !value || !(s.authority || s.interrupted || value.text || value.pending);
    if (value && $("draft").value !== value.text) $("draft").value = value.text;
    $("send").disabled = !canSubmit || running;
    $("steer").disabled = !canSubmit || !running || !has(link, "steer");
    $("stop").setAttribute("aria-disabled", String(!canStop));
    $("check-delivery").hidden = !write || s.authority !== "owner" || !has(link, "delivery_status", "delivery_id") ||
      value?.pending?.state !== "uncertain";
    $("delivery-status").textContent = value?.notice || (write && !canDeliver ? "This server did not negotiate guarded delivery. Update zeta to send." : "");
    view.update(s.older ?? s.model, s.model ? "No messages on this page." : s.note || "No transcript loaded.", reset, anchor);
  }
  function initialize(row, note, {focus = true} = {}) {
    saveReading(selected);
    cancelReclaim();
    close();
    generation++;
    receiver = undefined;
    selected = {row, ...row, note, cursors: [], eventRevision: 0};
    view.show(selected);
    catalogChanged();
    paint(true);
    if (focus) $("session-title").focus();
    return selected;
  }
  async function lock(s, work) {
    if (busy || !active(s)) return;
    busy = true;
    paint();
    const epoch = generation;
    try { await work(); }
    catch (error) { if (active(s) && epoch === generation) s.note = failed(error); }
    finally {
      if (epoch === generation) {
        busy = false;
        paint();
      }
    }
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
  async function read(s, {restore = true} = {}) {
    if (resident(s) && canReplay(catalog)) return connect(s, "reader", null, null, {restore});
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
    let anchor = null;
    const saved = restore ? readingPositions.get(s.session_id) : null;
    if (saved && saved.mode === "stored") {
      if (saved.cursors.length) {
        try {
          const olderResp = await readStored(s, saved.cursors.at(-1));
          if (!active(s)) return;
          const olderPage = setPage(s, olderResp, "stored");
          s.cursors = [...saved.cursors];
          s.older = olderPage.model;
          s.next = olderPage.next;
          if (!saved.follow) anchor = saved.anchor;
        } catch { /* Fall back to the newest stored page if a saved cursor is invalid. */ }
      } else if (!saved.follow) {
        anchor = saved.anchor;
      }
    }
    paint(true, anchor);
  }
  async function reconcileSettledTools(s, target) {
    if (!s?.model?.hasUnreconciledTools || !s.live || !target || link !== target || !has(target, "session_history")) return;
    const epoch = generation;
    try {
      const page = await target.rpc.call("session_history", {session_id: s.session_id, before: null});
      if (epoch === generation && active(s) && link === target && s.live && Array.isArray(page?.messages)) {
        if (s.model.reconcileTools(page.messages)) paint();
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
        s.model?.settleTools();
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
      Object.assign(s, setPage(s, page, "live"), {newest: page.next_before});
      paint();
    }
    await reconcileIdlePages(s, target, record, revision, epoch, page);
  }
  async function join(s, target, kind, retry = true, {restore = true} = {}) {
    const id = s.session_id;
    let invalid;
    let installed = false;
    const feed = replay(s, (reason) => {
      invalid = reason ?? "gap";
      if (installed) invalidate(s, target, kind, invalid);
    }, (frame, approvals) => {
      s.approvals = approvals;
      s.eventRevision = (s.eventRevision ?? 0) + 1;
      if (!frame.agent_instance_id && !frame.delegated) {
        if (["agent_start", "turn_start"].includes(frame.event)) { s.turn = "running"; cancelParticipantCheck(); }
        if (["agent_end", "turn_aborted", "served_turn_end"].includes(frame.event)) {
          s.turn = "idle";
          if (installed && s.model?.hasUnreconciledTools) void reconcileSettledTools(s, target);
        }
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
      if (retry && error.code === -32009 && active(s) && link === target) return join(s, target, kind, false, {restore});
      throw error;
    }
    if (!active(s) || link !== target) return;
    if (kind === "participant" && (page.interaction?.role !== "participant" || page.interaction.session_id !== id)) throw new Error("Invalid interaction");
    Object.assign(s, setPage(s, page, "live"), {turn: page.status.state, mode: "live", newest: page.next_before,
      older: null, cursors: [], note: "", interrupted: false, reclaiming: false, reclaimable: false});
    feed.install(page);
    if (invalid) {
      if (retry) return join(s, target, kind, false, {restore});
      throw new Error("Lost replay baseline");
    }
    installed = true;
    s.live = true;
    s.approvals = feed.approvalCount;
    s.authority = kind === "reader" ? null : kind;
    if (s.next == null && s.model.trimmed && has(target, "session_history")) {
      try {
        const bounded = await target.rpc.call("session_history", {session_id: id, before: null});
        if (active(s) && link === target && s.live && !s.older && bounded?.next_before != null) {
          s.newest = s.next = bounded.next_before;
          s.validator = bounded.history_validator;
        }
      } catch { /* Older will retry session_history on demand. */ }
    }
    if (!active(s) || link !== target) return;
    let anchor = null;
    const saved = restore ? readingPositions.get(id) : null;
    if (saved && saved.mode === "live") {
      if (saved.cursors.length && saved.validator && has(target, "session_history")) {
        try {
          const olderResp = await target.rpc.call("session_history", {
            session_id: id, before: saved.cursors.at(-1), history_validator: saved.validator,
          });
          if (active(s) && link === target && s.live) {
            const olderPage = setPage(s, olderResp, "live");
            s.cursors = [...saved.cursors];
            s.older = olderPage.model;
            s.next = olderPage.next;
            s.validator = saved.validator;
            if (!saved.follow) anchor = saved.anchor;
          }
        } catch { /* Fall back to the newest live page if saved cursor went stale. */ }
      } else if (!saved.follow) {
        anchor = saved.anchor;
      }
    }
    paint(true, anchor);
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
  async function connect(s, kind, method, reclaim, {restore = true} = {}) {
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
          close();
          if (error?.upgrade && attempt + 1 < reclaimMaxTries && epoch === generation && active(s) && catalog && s.interrupted) {
            s.note = "Reconnecting to the resident session…";
            scheduleReclaim(s, instance, attempt + 1);
          } else {
            s.reclaiming = false;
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
    s.reclaiming = true;
    // A close rejects in-flight requests first; let their handlers mark uncertainty.
    scheduleReclaim(s, target.instance, 0);
    paint();
  }
  function acquire(s, kind, method, {reclaim = null, focusComposer = false} = {}) {
    cancelReclaim();
    void lock(s, async () => {
      s.note = method === "new_session" ? "Opening a new session…" :
        reclaim ? "Reclaiming the selected session…" : "Acquiring the selected session…";
      paint();
      try {
        await connect(s, kind, method, reclaim, {restore: !method});
        if (focusComposer && active(s) && s.authority && !$("composer").hidden) {
          $("draft").focus();
        }
      } catch (error) {
        close();
        if (kind === "participant" && error?.reason === "session_mismatch" && resident(s)) {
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
  async function older(s) {
    if (s.mode === "live" && (!s.live || !has(link, "session_history"))) return;
    if (s.next == null && !(s.mode === "live" && !s.older && s.model?.trimmed)) return;
    const target = link;
    let cursor = s.next;
    if (cursor == null) {
      const newest = await target.rpc.call("session_history", {session_id: s.session_id, before: null});
      if (!active(s) || !s.live || link !== target) return;
      if (newest?.next_before == null) return;
      s.newest = cursor = newest.next_before;
      s.validator = newest.history_validator;
    }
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
  $("older").onclick = () => {
    if ($("older").getAttribute("aria-disabled") === "true") return;
    const s = selected;
    void lock(s, () => older(s));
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
  $("back-sessions").onclick = () => view.catalog();
  $("new-session").onclick = () => {
    if ($("new-session").getAttribute("aria-disabled") === "true" || busy || !catalog) return;
    acquire(initialize({name: "New session"}, "Opening a new session…"), "owner", "new_session");
  };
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
          if (s.turn === "idle") {
            s.model?.settleTools();
            delivery.turnEnded(s.session_id);
            void reconcileSettledTools(s, source);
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
          s.model?.settleTurn(true);
          delivery.turnEnded(s.session_id);
          void reconcileSettledTools(s, source);
        }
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
      close();
      if (selected) {
        selected.interrupted ||= selected.authority === "owner";
        selected.reclaiming = false;
        selected.live = false;
        selected.authority = null;
        selected.note = "Offline. Connect to read or resume this session.";
      }
      paint();
    },
    syncRows(rows) {
      if (!catalog || busy || !selected?.session_id || !Array.isArray(rows)) return;
      const fresh = rows.find((row) => row.session_id === selected.session_id);
      if (!fresh) return;
      const changed = fresh.resident !== selected.row.resident ||
        fresh.in_use !== selected.row.in_use ||
        fresh.in_scope !== selected.row.in_scope;
      if (selected.authority && selected.live && fresh.resident === true) {
        selected.row = fresh;
        selected.name = fresh.name;
        view.show(selected);
        paint();
        return;
      }
      if (changed || selected.reclaimable || (!selected.live && !selected.interrupted && selected.mode !== "stored")) {
        const s = initialize(fresh, "Loading transcript…", {focus: false});
        void lock(s, () => read(s));
      } else {
        selected.row = fresh;
        selected.name = fresh.name;
        view.show(selected);
        paint();
      }
    },
    select(row) {
      if (!catalog || busy) return;
      if (row.session_id === selected?.session_id && selected.authority && selected.live && row.resident === true) {
        selected.row = row;
        selected.name = row.name;
        view.show(selected);
        paint();
        $("session-title").focus();
        return;
      }
      const s = initialize(row, "Loading transcript…");
      void lock(s, () => read(s));
    },
  };
}

import {$} from "./transcript.js";
import {formatArguments} from "./replay.js";

const methods = ["approve", "deny"];
const make = (tag, text) => Object.assign(document.createElement(tag), {textContent: text});

function setButtonDisabled(button, disabled) {
  if (!disabled) {
    button.disabled = false;
    button.removeAttribute("tabindex");
    button.setAttribute("aria-disabled", "false");
    return;
  }
  button.setAttribute("aria-disabled", "true");
  if (document.activeElement === button) {
    button.disabled = false;
    button.tabIndex = -1;
  } else {
    button.disabled = true;
    button.removeAttribute("tabindex");
  }
}

function outcomeText(method, decision, lostRace) {
  const approved = decision === "allow" || decision === "approve";
  const denied = decision === "deny";
  if (lostRace) {
    if (approved) return "Another tab or device already approved this.";
    if (denied) return "Another tab or device already denied this.";
    return "Request already resolved or expired.";
  }
  if (approved && method === "approve") return "Approval recorded.";
  if (denied && method === "deny") return "Denial recorded.";
  if (approved) return "Another tab or device already approved this.";
  if (denied) return "Another tab or device already denied this.";
  return "Decision not confirmed.";
}

export function approvalView(reconcile, onPanelChange = null) {
  const cards = new Map();
  const list = $("approval-cards");
  const status = $("approval-status");
  const jump = $("approval-jump");
  const layout = document.querySelector(".layout");
  const trigger = $("open-approvals");
  const closeBtn = $("close-approvals");
  const panel = $("approval-panel");
  const emptyNote = $("approval-empty");
  let scope;
  let notice = null;
  let pendingDecision = null;
  let panelOpen = false;
  let panelOnScreen = false;

  function syncJumpVisibility() {
    if (!jump) return;
    const hideJump = !cards.size || panelOnScreen;
    if (hideJump && document.activeElement === jump) {
      (firstEnabledButton() ?? $("approval-panel"))?.focus();
    }
    jump.hidden = hideJump;
    if (cards.size) {
      jump.textContent = cards.size === 1 ? "Jump to pending approval" : `Jump to pending approvals (${cards.size})`;
    }
  }

  function refreshPanelOnScreen() {
    if (!panel || panel.hidden) {
      panelOnScreen = false;
      syncJumpVisibility();
      return;
    }
    const r = panel.getBoundingClientRect();
    panelOnScreen = r.height > 0 && r.bottom > 0 && r.top < window.innerHeight;
    syncJumpVisibility();
  }

  if (panel && typeof IntersectionObserver !== "undefined") {
    const observer = new IntersectionObserver((entries) => {
      const entry = entries.at(-1);
      panelOnScreen = Boolean(entry && entry.isIntersecting && !panel.hidden);
      syncJumpVisibility();
    }, {threshold: 0.1});
    observer.observe(panel);
  }

  function firstEnabledButton() {
    return [...cards.values()]
      .map((card) => card.controls[0])
      .find((button) => !button.disabled && button.getAttribute("aria-disabled") !== "true");
  }

  const emptyTextFor = (state) => {
    if (state?.pending != null) return "No pending approvals.";
    if (state?.inUseElsewhere) return "Approvals for a session owned by another process are not visible here.";
    return "This session is not running. Approvals show only for live sessions.";
  };

  function closePanel(focusTarget = "trigger", {fromHistory = false} = {}) {
    if (!panelOpen && layout?.dataset.panel !== "approvals") return;
    panelOpen = false;
    if (layout?.dataset.panel === "approvals") delete layout.dataset.panel;
    trigger?.setAttribute("aria-expanded", "false");
    if (panel) panel.hidden = !cards.size && !scope?.truncated;
    if (!fromHistory) onPanelChange?.(null);
    if (focusTarget === "trigger" && trigger && trigger.offsetParent !== null) {
      trigger.focus();
    } else if (focusTarget === "draft") {
      if (!$("composer").hidden && !$("draft").disabled) $("draft").focus();
      else if (trigger && trigger.offsetParent !== null) trigger.focus();
      else $("session-title").focus();
    }
  }

  function openPanel({fromHistory = false} = {}) {
    if (!layout) return false;
    const wasOpen = panelOpen;
    panelOpen = true;
    layout.dataset.panel = "approvals";
    trigger?.setAttribute("aria-expanded", "true");
    if (panel) panel.hidden = false;
    if (emptyNote) {
      emptyNote.textContent = emptyTextFor(scope);
      emptyNote.hidden = cards.size > 0 || Boolean(scope?.truncated);
    }
    if (!fromHistory && !wasOpen) onPanelChange?.("approvals");
    (firstEnabledButton() ?? closeBtn ?? panel)?.focus();
    return true;
  }

  if (trigger) {
    trigger.onclick = () => {
      if (panelOpen) closePanel("trigger");
      else openPanel();
    };
  }
  if (closeBtn) closeBtn.onclick = () => closePanel("trigger");
  if (panel) {
    panel.addEventListener("keydown", (event) => {
      if (event.key !== "Escape" || !panelOpen || event.defaultPrevented || event.isComposing) return;
      event.preventDefault();
      closePanel("trigger");
    });
  }

  if (jump) {
    jump.onclick = (event) => {
      event.preventDefault();
      const target = firstEnabledButton() ?? $("approval-panel");
      target.focus();
    };
  }

  const hasOtherPending = (pending, id) => {
    if (!pending) return false;
    for (const key of pending.keys()) if (key !== id) return true;
    return false;
  };

  function setNotice(requestId, text, kind, {whilePending = false, awaitingResolution = false, method = null} = {}) {
    if (!text || hasOtherPending(scope?.pending, requestId)) {
      notice = null;
    } else {
      notice = {requestId, text, kind, whilePending, awaitingResolution, method, seenLastId: scope?.lastApprovalId};
    }
    status.textContent = notice?.text ?? "";
  }

  async function decide(card, method) {
    const {root, link, pending, writable} = scope;
    const id = card.row.request_id;
    if (!writable || card.waiting || !link?.requests.includes(method)) return;
    if (cards.get(id) !== card || pending?.get(id) !== card.row) {
      const decision = scope.resolutions?.get(id);
      if (decision) setNotice(id, outcomeText(method, decision, true), "outcome");
      return;
    }
    if (card.row.resolution_pending) {
      setNotice(id, outcomeText(method, card.row.resolution_pending, true), "outcome", {
        awaitingResolution: true, method,
      });
      return;
    }
    const row = card.row;
    card.waiting = true;
    buttons(card);
    pendingDecision = {root, link, requestId: id, method};
    setNotice(id, "Recording decision…", "pending", {whilePending: true});
    // This socket is attached to exactly one root for its lifetime. Approve/deny
    // take the wire request ID, not a tool-call ID or a session_id parameter.
    const current = () => scope.root === root && scope.link === link;
    try {
      const ack = await link.rpc.call(method, {request_id: id});
      if (ack?.accepted !== true || ack.request_id !== id || ack.decision !== method) throw new Error();
      if (pendingDecision?.root === root && pendingDecision.requestId === id) pendingDecision = null;
      if (current()) {
        setNotice(id, method === "approve" ? "Approval recorded." : "Denial recorded.", "outcome");
        if (scope.pending?.get(id) === row) await reconcile(root, link);
      }
    } catch (error) {
      if (!current()) return;
      if (pendingDecision?.root === root && pendingDecision.requestId === id) pendingDecision = null;
      setNotice(id, error.code === -32006 ? "Request already resolved or expired. Checking live state…" :
        "Decision not confirmed. Checking live state…", "pending", {whilePending: true});
      await reconcile(root, link);
      if (current()) {
        const pendingRow = scope.pending?.get(id);
        const stillPending = Boolean(pendingRow);
        const decision = scope.resolutions?.get(id) ?? pendingRow?.resolution_pending;
        const lostRace = error.code === -32006;
        const text = lostRace ? outcomeText(method, decision, true) :
          stillPending ? "Decision not confirmed. Check the current requests before trying again." :
            outcomeText(method, decision, false);
        setNotice(id, text, "outcome", {
          whilePending: !lostRace && stillPending,
          awaitingResolution: lostRace && stillPending,
          method,
        });
        // Do not re-enable an uncertain request from the old snapshot.
        if (scope.pending?.get(id) === row) buttons(card);
      }
    }
  }

  function buttons(card) {
    const {writable, link} = scope;
    for (const [i, method] of methods.entries()) {
      const disabled = !writable || !link?.requests.includes(method) || card.waiting || Boolean(card.row.resolution_pending);
      setButtonDisabled(card.controls[i], disabled);
    }
    card.state.textContent = card.row.resolution_pending ? "Serve is recording a decision." : "";
  }

  function create(row) {
    const item = make("li", "");
    const title = make("strong", String(row.tool_call?.name ?? "Tool request"));
    const header = [title];
    if (row.delegated || row.agent_instance_id) {
      const meta = make("p", "Delegated");
      meta.className = "meta";
      header.push(meta);
    }
    const actions = document.createElement("div");
    actions.className = "actions";
    const controls = [make("button", "Approve once"), make("button", "Deny")];
    const state = make("p", "");
    state.className = "help";
    const detail = document.createElement("details");
    detail.open = true;
    detail.append(make("summary", "Request details"));
    if (row.label) detail.append(make("pre", row.label));
    const args = row.tool_call?.arguments;
    if (args !== undefined) detail.append(make("pre", formatArguments(args)));
    const idRow = make("p", "Request ID: ");
    idRow.className = "approval-id";
    idRow.append(make("code", String(row.request_id)));
    detail.append(idRow);
    const card = {row, item, controls, state, waiting: false};
    controls.forEach((button, i) => {
      button.type = "button";
      button.onclick = () => void decide(card, methods[i]);
      button.addEventListener("blur", () => {
        if (button.getAttribute("aria-disabled") === "true") {
          button.disabled = true;
          button.removeAttribute("tabindex");
        }
      });
    });
    actions.append(...controls);
    item.append(...header, actions, state, detail);
    return card;
  }

  const update = (next) => {
    const prev = scope;
    if (prev?.root !== next.root) {
      notice = null;
      pendingDecision = null;
      closePanel(null, {fromHistory: true});
    } else if (prev?.link !== next.link) {
      if (notice?.kind === "pending") notice = null;
      if (!next.live && !next.disconnected) {
        notice = null;
        pendingDecision = null;
      }
    }
    scope = next;
    if (pendingDecision && pendingDecision.root === next.root && next.live && next.link !== pendingDecision.link) {
      const {requestId, method} = pendingDecision;
      pendingDecision = null;
      const stillPending = Boolean(next.pending?.has(requestId));
      const text = stillPending ? "Decision not confirmed." : outcomeText(method, next.resolutions?.get(requestId), false);
      setNotice(requestId, text, "outcome", {whilePending: stillPending});
    }
    const {pending, writable} = next;
    if (notice) {
      if (hasOtherPending(pending, notice.requestId)) {
        notice = null;
      } else if (next.lastApprovalId && next.lastApprovalId !== notice.requestId && next.lastApprovalId !== notice.seenLastId) {
        notice = null;
      } else if (notice.awaitingResolution) {
        const resolved = next.resolutions?.get(notice.requestId) ?? pending?.get(notice.requestId)?.resolution_pending;
        if (resolved) notice.text = outcomeText(notice.method, resolved, true);
        if (!pending?.has(notice.requestId) && !next.disconnected) notice.awaitingResolution = false;
      } else if (notice.whilePending && !pending?.has(notice.requestId) && !next.disconnected) {
        notice = null;
      }
    }
    let hadFocus = false;
    for (const [id, card] of cards) {
      if (pending?.get(id) === card.row) continue;
      if (card.item.contains(document.activeElement) || (card.waiting && document.activeElement === document.body)) {
        hadFocus = true;
      }
      card.item.remove();
      cards.delete(id);
    }
    for (const [id, row] of pending ?? []) {
      if (!cards.has(id)) {
        const card = create(row);
        cards.set(id, card);
        list.append(card.item);
      }
      buttons(cards.get(id));
    }
    if (jump && !cards.size && document.activeElement === jump) hadFocus = true;
    if (hadFocus) {
      const nextButton = firstEnabledButton();
      if (nextButton) nextButton.focus();
      else if (panelOpen) closePanel("draft");
      else if (!$("composer").hidden && !$("draft").disabled) $("draft").focus();
      else $("session-title").focus();
    }
    if (trigger) {
      trigger.textContent = cards.size ? `Approvals (${cards.size})` : "Approvals";
      trigger.dataset.pending = cards.size ? "true" : "false";
    }
    status.textContent = notice?.text ?? "";
    if (emptyNote) {
      emptyNote.textContent = emptyTextFor(next);
      emptyNote.hidden = cards.size > 0 || Boolean(next.truncated);
    }
    $("approval-panel").hidden = !cards.size && !next.truncated && !panelOpen;
    refreshPanelOnScreen();
    $("approval-help").textContent = [
      cards.size && !writable ? (
        next.disconnected ? "Connection lost. You can decide after the session reconnects." :
        next.observer ? "Read-only observer. A controller must decide." :
        next.readOnly ? "Read-only. Join live work or resume this session to decide." : "Updating live state…"
      ) : "",
      next.truncated ? "Serve limited this list. Reload the transcript to check for more requests." : "",
    ].filter(Boolean).join(" ");
  };
  update.openPanel = (opts) => openPanel(opts);
  update.closePanel = (focusTarget = null, opts) => closePanel(focusTarget, opts);
  update.isOpen = () => panelOpen;
  return update;
}

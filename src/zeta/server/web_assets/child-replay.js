import {projection, staticSettleState} from "./replay.js";
import {$} from "./transcript.js";
import {renderMarkdown} from "./markdown.js";
import {renderToolCard, sameDiff} from "./diff.js";

export const childFeatures = ["child_runs", "child_run_events", "child_run_history", "child_recovery"];
export const isTerminal = (status) => status === "completed" || status === "failed" || status === "canceled";

function own(row, runId) {
  return row && !row.delegated && (row.agent_instance_id == null || row.agent_instance_id === runId);
}

function frameAgent(frame) {
  return frame?.agent_instance_id ?? frame?.data?.agent_instance_id ?? null;
}

function unscoped(frame) {
  const data = frame.data && typeof frame.data === "object" && "agent_instance_id" in frame.data ?
    {...frame.data, agent_instance_id: undefined} : frame.data;
  const message = frame.message && {...frame.message, agent_instance_id: undefined, delegated: undefined};
  return {
    ...frame,
    agent_instance_id: undefined,
    delegated: undefined,
    ...(data !== undefined ? {data} : {}),
    ...(message !== undefined ? {message} : {}),
  };
}

function assistantSignature(message) {
  if (!message || message.role !== "assistant" || !Array.isArray(message.content)) return "";
  const texts = [];
  const tools = [];
  for (const block of message.content) {
    if (block?.type === "text" && typeof block.text === "string" && block.text) texts.push(block.text);
    else if (block?.type === "tool_use" && block.tool_call?.id) tools.push(block.tool_call.id);
  }
  return JSON.stringify([texts.join(""), tools]);
}

function markLastAssistantMidStream(model) {
  let lastKey, lastRow;
  for (const [key, row] of model.entries) { lastKey = key; lastRow = row; }
  if (lastRow?.kind === "assistant" && !lastRow.midStream) {
    model.entries.set(lastKey, {...lastRow, midStream: true});
  }
}

function markFollowups(model, hasEarlier) {
  let sawPrompt = Boolean(hasEarlier);
  for (const [key, row] of model.entries) {
    if (row.kind !== "user") continue;
    if (sawPrompt) {
      if (!row.followup) model.entries.set(key, {...row, followup: true});
    } else {
      sawPrompt = true;
    }
  }
}

export function childPage(page, runId, {hasNewer = false, terminal = false, fidelity = false} = {}) {
  if (!Array.isArray(page?.messages)) throw new Error("Invalid child history");
  const model = projection(null, {fidelity});
  for (const row of page.messages) {
    if (own(row, runId)) {
      model.message({...row, agent_instance_id: undefined});
      const settled = staticSettleState(row);
      if (settled) model.settleStaticTools(settled);
    }
  }
  markFollowups(model, page.next_before != null);
  if (hasNewer) model.settleStaticTools("Result on newer page");
  else if (terminal) model.settleStaticTools("Done");
  return {model, before: page.next_before, validator: page.history_validator};
}

// Each sequenced frame advances the cursor, including ignored descendant events.
// Only this child's tool cards reflect pending approvals; the root panel owns decisions.
export function childReplay(sessionId, runId, changed, invalidated, lifecycle, onActivity, {fidelity = false} = {}) {
  let stream, seq, model;
  let queued = [];
  let bytes = 0;
  let invalid = false;
  let joinedWhileRunning = false;
  let partialActive = false;
  let partialText = "";
  let partialMidStream = false;
  let lastLiveAssistant = null;
  let hasEarlier = false;
  const pendingApprovals = new Map();
  function receive(frame) {
    if (invalid || frame?.session_id !== sessionId || typeof frame.stream_id !== "string") return;
    if (!stream) {
      bytes += JSON.stringify(frame).length;
      if (queued.length >= 64 || bytes > 1048576) { queued = null; invalid = true; }
      else queued.push(frame);
      return;
    }
    if (stream !== frame.stream_id) return;
    if (frame.event === "replay_stream_ended" || !Number.isSafeInteger(frame.seq) || frame.seq > seq + 1) {
      invalid = true;
      invalidated();
      return;
    }
    if (frame.seq <= seq) return;
    seq = frame.seq;
    if (["child_started", "child_progress", "child_ended"].includes(frame.event)) {
      lifecycle(frame);
      return;
    }
    const agent = frameAgent(frame);
    if (frame.event === "approval_request") {
      if (agent !== runId || !frame.tool_call?.id) return;
      if (typeof frame.request_id === "string" && frame.request_id) pendingApprovals.set(frame.request_id, frame);
      joinedWhileRunning = false;
      model.event(unscoped(frame));
      onActivity?.({event: frame.event, frame});
      changed();
      return;
    }
    if (frame.event === "approval_end") {
      const matched = agent === runId ||
        (agent == null && typeof frame.request_id === "string" && pendingApprovals.has(frame.request_id));
      if (!matched) return;
      if (typeof frame.request_id === "string") pendingApprovals.delete(frame.request_id);
      model.event(unscoped(frame));
      onActivity?.({event: frame.event, frame});
      changed();
      return;
    }
    if (agent !== runId) return;
    if (frame.event === "user_message") {
      if (frame.message && !own(frame.message, runId)) return;
      joinedWhileRunning = false;
      lastLiveAssistant = null;
      if (typeof frame.text === "string" && frame.text) {
        model.event(unscoped(frame));
        markFollowups(model, hasEarlier);
        onActivity?.({event: frame.event, frame});
        changed();
      } else if (frame.message) {
        model.message({...frame.message, agent_instance_id: undefined, delegated: undefined});
        markFollowups(model, hasEarlier);
        onActivity?.({event: frame.event, frame});
        changed();
      }
      return;
    }
    if (frame.delegated) return;
    if (!["assistant_delta", "assistant_reset", "assistant_message", "tool_start", "tool_output", "tool_end"].includes(frame.event)) return;
    if (frame.message && !own(frame.message, runId)) return;
    let firstDelta = false;
    if (frame.event === "assistant_delta" && frame.kind === "assistant" && typeof frame.delta === "string") {
      if (!partialActive) {
        partialActive = true;
        partialText = "";
        partialMidStream = joinedWhileRunning;
        lastLiveAssistant = null;
        firstDelta = true;
      }
      partialText += frame.delta;
    } else if (frame.event === "assistant_reset") {
      partialActive = false;
      partialText = "";
      partialMidStream = false;
      joinedWhileRunning = false;
    } else if (frame.event === "assistant_message") {
      partialActive = false;
      partialText = "";
      partialMidStream = false;
      joinedWhileRunning = false;
      const sig = assistantSignature(frame.message);
      lastLiveAssistant = sig ? {frame, sig} : null;
    } else if (frame.event === "tool_end") {
      joinedWhileRunning = false;
    }
    model.event(unscoped(frame));
    if (frame.event === "assistant_delta" && partialMidStream) markLastAssistantMidStream(model);
    onActivity?.({event: frame.event, frame, firstDelta});
    changed();
  }
  return {
    receive,
    hasPendingApprovals() { return pendingApprovals.size > 0; },
    hasUncommittedAssistant() { return Boolean(lastLiveAssistant); },
    syncHistory(page) {
      const fresh = childPage(page, runId, {fidelity});
      const liveTools = [];
      for (const row of model?.entries.values() ?? []) {
        if (row.kind === "tool" && (row.state === "Running" || row.state === "Waiting for approval")) liveTools.push(row);
      }
      for (const req of pendingApprovals.values()) {
        fresh.model.event({event: "approval_request", ...req, delegated: undefined, agent_instance_id: undefined});
      }
      for (const live of liveTools) {
        const key = `tool:${live.toolId}`;
        const existing = fresh.model.entries.get(key);
        if (!existing || !["Done", "Error", "Stopped", "Denied"].includes(existing.state)) {
          fresh.model.entries.set(key, {
            ...live,
            args: existing?.args || live.args,
            summary: live.summary || existing?.summary,
            text: (live.text?.length ?? 0) >= (existing?.text?.length ?? 0) ? live.text : existing.text,
            state: existing?.state === "Waiting for approval" ? "Waiting for approval" : live.state,
            ...(fidelity ? {
              rawArgs: live.rawArgs ?? existing?.rawArgs,
              argumentsTruncated: live.argumentsTruncated || existing?.argumentsTruncated || false,
              diff: live.diff ?? existing?.diff ?? null,
            } : {}),
          });
        }
      }
      if (lastLiveAssistant && !partialActive) {
        let lastOwn = null;
        for (const row of page.messages) {
          if (own(row, runId) && (row.role === "assistant" || row.role === "user")) lastOwn = row;
        }
        if (lastOwn?.role === "assistant" && assistantSignature(lastOwn) === lastLiveAssistant.sig) {
          lastLiveAssistant = null;
        } else {
          const f = lastLiveAssistant.frame;
          fresh.model.event({...f, agent_instance_id: undefined, delegated: undefined,
            message: f.message && {...f.message, agent_instance_id: undefined, delegated: undefined}});
        }
      }
      if (partialActive && partialText) {
        fresh.model.event({event: "assistant_delta", kind: "assistant", delta: partialText});
        if (partialMidStream) markLastAssistantMidStream(fresh.model);
      }
      model = fresh.model;
      hasEarlier = fresh.before != null;
      return fresh;
    },
    install(response, proj) {
      if (invalid || typeof response.replay?.stream_id !== "string" ||
          !Number.isSafeInteger(response.replay.history_seq)) throw new Error("Invalid child replay");
      ({stream_id: stream, history_seq: seq} = response.replay);
      model = proj;
      hasEarlier = response.next_before != null;
      joinedWhileRunning = Boolean(response.child && !isTerminal(response.child.status) && response.child.current_step !== "starting");
      for (const request of response.status?.pending_approvals ?? []) {
        if (request?.agent_instance_id === runId && request.tool_call?.id) {
          if (typeof request.request_id === "string" && request.request_id) pendingApprovals.set(request.request_id, request);
          model.event({event: "approval_request", ...request, delegated: undefined, agent_instance_id: undefined});
        }
      }
      const waiting = queued;
      queued = null;
      for (const frame of waiting) receive(frame);
    },
  };
}

function element(tag, className, value = "") {
  const el = document.createElement(tag);
  if (className) el.className = className;
  el.textContent = value;
  return el;
}

function sameRow(a, b) {
  if (a === b) return true;
  if (!a || !b || a.kind !== b.kind) return false;
  if (a.kind === "tool") {
    return a.name === b.name && a.state === b.state && a.args === b.args && a.summary === b.summary &&
      a.text === b.text && sameDiff(a.diff, b.diff);
  }
  return a.text === b.text && Boolean(a.midStream) === Boolean(b.midStream) && Boolean(a.followup) === Boolean(b.followup);
}

// sentHere(text): this tab sent that follow-up (others came from the parent).
export function childTranscript(onLoadEarlier = null, sentHere = () => false) {
  const scroll = $("child-scroll"), list = $("child-entries");
  const nodes = new Map();
  let model, queued = false, follow = true, resetPending = false, hasEarlier = false, canLoadEarlier = false;
  function bottom() { scroll.scrollTop = scroll.scrollHeight; }
  scroll.addEventListener("scroll", () => {
    if (scroll.offsetHeight) follow = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 32;
  });
  function flush() {
    queued = false;
    if (resetPending || !model) {
      if (list.contains(document.activeElement)) scroll.focus();
      list.replaceChildren();
      nodes.clear();
    }
    resetPending = false;
    for (const [key, previous] of nodes) {
      const nextRow = model?.entries.get(key);
      if (nextRow && nextRow.kind === previous.row.kind) continue;
      if (previous.li.contains(document.activeElement)) scroll.focus();
      previous.li.remove();
      nodes.delete(key);
    }
    let cursor = list.firstChild;
    for (const [key, row] of model?.entries ?? []) {
      const prior = nodes.get(key);
      const li = prior?.li ?? element("li", "entry");
      const earlierChanged = row.kind === "tool" && (prior?.hasEarlier !== hasEarlier || prior?.canLoadEarlier !== canLoadEarlier);
      if (!prior || !sameRow(prior.row, row) || earlierChanged) {
        li.dataset.kind = row.kind;
        const open = li.firstChild?.open;
        if (row.kind === "tool") {
          const details = li.firstChild ?? element("details", "tool");
          if (!prior) li.append(details);
          details.open = Boolean(open);
          renderToolCard(details, row, {hasEarlier, canLoadEarlier, onLoadEarlier});
        } else if (row.kind === "assistant") {
          if (!prior) li.append(element("p", "entry-label", ""), element("div", "entry-text entry-markdown"));
          li.firstChild.textContent = row.midStream ? "Child assistant · joined mid-message" : "Child assistant";
          renderMarkdown(li.lastChild, row.text);
        } else {
          if (!prior) li.append(element("p", "entry-label", ""), element("p", "entry-text"));
          li.firstChild.textContent = row.kind === "user" ?
            (row.followup ? (sentHere(row.text) ? "Your follow-up" : "Parent follow-up") : "Child prompt") : "Child event";
          li.lastChild.textContent = row.text;
        }
      }
      if (li !== cursor) list.insertBefore(li, cursor);
      else cursor = cursor.nextSibling;
      nodes.set(key, {li, row, hasEarlier, canLoadEarlier});
    }
    $("child-empty").hidden = nodes.size !== 0;
    if (follow) bottom();
  }
  return (next, empty, reset = false, {hasEarlier: earlier = false, canLoadEarlier: canEarlier = false} = {}) => {
    if (reset) { follow = true; resetPending = true; }
    model = next;
    hasEarlier = Boolean(earlier);
    canLoadEarlier = Boolean(canEarlier);
    $("child-empty").textContent = empty;
    if (!queued) { queued = true; requestAnimationFrame(flush); }
  };
}

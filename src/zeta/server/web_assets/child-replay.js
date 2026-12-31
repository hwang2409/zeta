import {projection} from "./replay.js";
import {$} from "./transcript.js";

export const childFeatures = ["child_runs", "child_run_events", "child_run_history", "child_recovery"];

function own(row, runId) {
  return row && !row.delegated && (row.agent_instance_id == null || row.agent_instance_id === runId);
}

function frameAgent(frame) {
  return frame?.agent_instance_id ?? frame?.data?.agent_instance_id ?? null;
}

export function childPage(page, runId) {
  if (!Array.isArray(page?.messages)) throw new Error("Invalid child history");
  const model = projection();
  for (const row of page.messages) {
    if (own(row, runId)) model.message({...row, agent_instance_id: undefined});
  }
  return {model, before: page.next_before, validator: page.history_validator};
}

// Each sequenced frame advances the cursor, including ignored descendant events.
// Only this child's tool cards reflect pending approvals; the root panel owns decisions.
export function childReplay(sessionId, runId, changed, invalidated, lifecycle) {
  let stream, seq, model;
  let queued = [];
  let bytes = 0;
  let invalid = false;
  const pendingApprovals = new Set();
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
      if (typeof frame.request_id === "string" && frame.request_id) pendingApprovals.add(frame.request_id);
      model.event({...frame, delegated: undefined, agent_instance_id: undefined});
      changed();
      return;
    }
    if (frame.event === "approval_end") {
      const matched = agent === runId ||
        (agent == null && typeof frame.request_id === "string" && pendingApprovals.has(frame.request_id));
      if (!matched) return;
      if (typeof frame.request_id === "string") pendingApprovals.delete(frame.request_id);
      model.event({...frame, delegated: undefined, agent_instance_id: undefined});
      changed();
      return;
    }
    if (agent !== runId || frame.delegated) return;
    if (!["user_message", "assistant_delta", "assistant_reset", "assistant_message", "tool_start", "tool_output", "tool_end"].includes(frame.event)) return;
    if (frame.message && !own(frame.message, runId)) return;
    model.event({...frame, agent_instance_id: undefined, delegated: undefined,
      message: frame.message && {...frame.message, agent_instance_id: undefined, delegated: undefined}});
    changed();
  }
  return {
    receive,
    hasPendingApprovals() { return pendingApprovals.size > 0; },
    install(response, proj) {
      if (invalid || typeof response.replay?.stream_id !== "string" ||
          !Number.isSafeInteger(response.replay.history_seq)) throw new Error("Invalid child replay");
      ({stream_id: stream, history_seq: seq} = response.replay);
      model = proj;
      for (const request of response.status?.pending_approvals ?? []) {
        if (request?.agent_instance_id === runId && request.tool_call?.id) {
          if (typeof request.request_id === "string" && request.request_id) pendingApprovals.add(request.request_id);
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

export function childTranscript() {
  const scroll = $("child-scroll"), list = $("child-entries");
  const nodes = new Map();
  let model, visible, queued = false, follow = true;
  function bottom() { scroll.scrollTop = scroll.scrollHeight; }
  scroll.addEventListener("scroll", () => {
    if (scroll.offsetHeight) follow = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 32;
  });
  function flush() {
    queued = false;
    if (visible !== model) {
      if (list.contains(document.activeElement)) scroll.focus();
      list.replaceChildren();
      nodes.clear();
      visible = model;
    }
    for (const [key, previous] of nodes) {
      if (model?.entries.has(key)) continue;
      if (previous.li.contains(document.activeElement)) scroll.focus();
      previous.li.remove();
      nodes.delete(key);
    }
    for (const [key, row] of model?.entries ?? []) {
      const prior = nodes.get(key);
      if (prior?.row === row) continue;
      const li = prior?.li ?? element("li", "entry");
      li.dataset.kind = row.kind;
      const open = li.firstChild?.open;
      if (row.kind === "tool") {
        const details = li.firstChild ?? element("details", "tool");
        if (!prior) {
          const summary = element("summary", "");
          summary.append(element("strong", ""), element("span", ""));
          const body = element("div", "tool-body");
          body.append(
            element("p", "entry-label", "Arguments"), element("pre", "tool-output"),
            element("p", "entry-label", "Output"), element("pre", "tool-output"),
          );
          details.append(summary, body);
          li.append(details);
        }
        details.open = Boolean(open);
        const [summary, body] = details.children;
        summary.firstChild.textContent = row.name;
        summary.lastChild.textContent = row.state;
        body.children[1].textContent = row.args || "Not available";
        body.children[3].textContent = row.text || "No output";
      } else {
        if (!prior) li.append(element("p", "entry-label", row.kind === "assistant" ? "Child assistant" : row.kind === "user" ? "Child prompt" : "Child event"), element("p", "entry-text"));
        li.lastChild.textContent = row.text;
      }
      if (!prior) list.append(li);
      nodes.set(key, {li, row});
    }
    $("child-empty").hidden = nodes.size !== 0;
    if (follow) bottom();
  }
  return (next, empty, reset = false) => {
    if (reset) { follow = true; }
    model = next;
    $("child-empty").textContent = empty;
    if (!queued) { queued = true; requestAnimationFrame(flush); }
  };
}

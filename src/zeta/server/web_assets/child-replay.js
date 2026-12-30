import {projection} from "./replay.js";
import {$} from "./transcript.js";

export const childFeatures = ["child_runs", "child_run_events", "child_run_history", "child_recovery"];

function own(row, runId) {
  return row && !row.delegated && (row.agent_instance_id == null || row.agent_instance_id === runId);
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
// No root status or approval baseline enters the child view.
export function childReplay(sessionId, runId, changed, invalidated, lifecycle) {
  let stream, seq, model;
  let queued = [];
  let bytes = 0;
  let invalid = false;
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
    if (frame.agent_instance_id !== runId || !own(frame, runId)) return;
    if (!["user_message", "assistant_delta", "assistant_reset", "assistant_message", "tool_start", "tool_output", "tool_end"].includes(frame.event)) return;
    if (frame.message && !own(frame.message, runId)) return;
    model.event({...frame, agent_instance_id: undefined,
      message: frame.message && {...frame.message, agent_instance_id: undefined}});
    changed();
  }
  return {
    receive,
    install(response, projection) {
      if (invalid || typeof response.replay?.stream_id !== "string" ||
          !Number.isSafeInteger(response.replay.history_seq)) throw new Error("Invalid child replay");
      ({stream_id: stream, history_seq: seq} = response.replay);
      model = projection;
      const waiting = queued;
      queued = null;
      for (const frame of waiting) receive(frame);
    },
  };
}

function element(tag, className, value = "") {
  const el = document.createElement(tag);
  el.className = className;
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
      const open = li.firstChild?.open;
      if (row.kind === "tool") {
        const details = li.firstChild ?? element("details", "tool");
        if (!prior) details.append(element("summary", ""), element("pre", "tool-body tool-output"));
        details.open = Boolean(open);
        details.firstChild.textContent = `${row.name} · ${row.state}`;
        details.lastChild.textContent = `Arguments\n${row.args || "Not available"}\n\nOutput\n${row.text || "No output"}`;
        if (!prior) li.append(details);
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

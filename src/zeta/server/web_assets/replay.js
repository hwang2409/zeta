// One chronological root projection. A child view will need its own projection and stream.
const entryLimit = 256;
const textLimit = 12000;
const clipped = (text) => text.length > textLimit ? `${text.slice(0, textLimit)}\n… preview truncated` : text;
const plain = (value) => clipped(typeof value === "string" ? value : JSON.stringify(value ?? "", null, 2));

export function projection() {
  const entries = new Map();
  let lastKey = 0;
  let partial;
  let trimmed = false;
  function put(key, row) {
    entries.set(key, row);
    if (entries.size > entryLimit) {
      entries.delete(entries.keys().next().value);
      trimmed = true;
    }
  }
  function text(kind, value, key = ++lastKey) {
    if (value) put(key, {kind, text: clipped(value)});
  }
  function tool(call, result, output) {
    const id = call?.id ?? result?.tool_call_id;
    if (!id) return;
    const key = `tool:${id}`;
    const previous = entries.get(key);
    put(key, {
      kind: "tool", name: call?.name ?? previous?.name ?? "Tool",
      args: call?.arguments === undefined ? previous?.args : plain(call.arguments),
      state: result ? (result.is_error ? "Error" : "Done") : previous?.state ?? "Running",
      text: result ? plain(result.content) : clipped(((previous?.text ?? "") + (output ?? "")).slice(-textLimit)),
    });
  }
  function message(row) {
    if (!row || row.agent_instance_id) return;
    if (row.tool_result) tool(null, row.tool_result);
    if (row.role === "assistant" || row.role === "user") {
      for (const block of Array.isArray(row.content) ? row.content : []) {
        if (block.type === "text") text(row.role, block.text);
        else if (block.type === "tool_use") tool(block.tool_call);
        else if (block.type === "image") text(row.role, "[Image attachment]");
      }
    } else if (row.event === "delivery_status" && row.status === "dropped") {
      text("notice", `Steering dropped${row.reason ? ` · ${row.reason}` : ""}${row.content ? `\n${plain(row.content)}` : ""}`);
    }
  }
  function resetPartial() {
    if (partial !== undefined) entries.delete(partial);
    partial = undefined;
  }
  function event(frame) {
    if (frame.agent_instance_id || frame.delegated) return;
    switch (frame.event) {
      case "user_message": text("user", frame.text); break;
      case "assistant_delta": {
        if (frame.kind !== "assistant" || typeof frame.delta !== "string") break;
        partial ??= ++lastKey;
        const prior = entries.get(partial)?.text ?? "";
        if (prior.length <= textLimit) text("assistant", prior + frame.delta, partial);
        break;
      }
      case "assistant_reset": resetPartial(); break;
      case "assistant_message": resetPartial(); message(frame.message); break;
      case "tool_start":
      case "tool_output":
      case "tool_end": tool(frame.tool_call, frame.tool_result, frame.output); break;
      case "delivery_status": message(frame); break;
      case "error": text("notice", frame.error?.message ?? "The turn failed."); break;
    }
  }
  return {entries, message, event, get trimmed() { return trimmed; }};
}

// The join baseline and tail are scoped to the exact root and opaque stream.
// Pending approvals stay keyed by request id for a future approval surface.
export function replay(session, invalidate, updated) {
  const sessionId = session.session_id;
  let stream;
  let seq;
  let waiting = [];
  let overflow = false;
  let pendingBytes = 0;
  const approvals = new Map();
  function approval(row) {
    const id = row.request_id;
    if (typeof id !== "string") return;
    if (row.event === "approval_end") approvals.delete(id);
    else if ((row.event === undefined || row.event === "approval_request") && approvals.size < 64) approvals.set(id, row);
  }
  function receive(frame) {
    if (frame?.session_id !== sessionId || typeof frame.stream_id !== "string") return;
    if (!stream) {
      if (waiting && !overflow) {
        pendingBytes += JSON.stringify(frame).length;
        if (waiting.length >= 64 || pendingBytes > 1024 * 1024) {
          waiting = [];
          overflow = true;
        } else waiting.push(frame);
      }
      return;
    }
    if (stream !== frame.stream_id) return;
    if (frame.event === "replay_stream_ended" || frame.seq !== seq + 1) {
      if (frame.event !== "replay_stream_ended" && Number.isSafeInteger(frame.seq) && frame.seq <= seq) return;
      stream = undefined;
      invalidate(frame.reason);
      return;
    }
    seq = frame.seq;
    if (frame.event === "approval_request" || frame.event === "approval_end") approval(frame);
    session.model.event(frame);
    updated(frame, approvals.size);
  }
  return {
    receive,
    install(page) {
      if (typeof page?.replay?.stream_id !== "string" || !Number.isSafeInteger(page.replay.history_seq) ||
          !["idle", "running", "tool"].includes(page.status?.state) || !Array.isArray(page.messages)) {
        throw new Error("Invalid replay baseline");
      }
      stream = page.replay.stream_id;
      seq = page.replay.history_seq;
      for (const request of page.status.pending_approvals ?? []) approval(request);
      for (const row of page.messages) if (row.event === "approval_request") approval(row);
      for (const row of page.messages) if (row.event === "approval_end") approval(row);
      const buffered = waiting;
      waiting = null;
      if (overflow) {
        stream = undefined;
        invalidate();
      } else for (const frame of buffered) receive(frame);
    },
    get approvalCount() { return approvals.size; },
  };
}

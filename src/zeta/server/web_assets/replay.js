// One chronological root projection. A child view will need its own projection and stream.
const entryLimit = 256;
const textLimit = 12000;
const clipped = (text) => text.length > textLimit ? `${text.slice(0, textLimit)}\n… preview truncated` : text;
const plain = (value) => clipped(typeof value === "string" ? value : JSON.stringify(value ?? "", null, 2));
export function formatArguments(args) {
  if (typeof args === "string") return args;
  if (args === null || typeof args !== "object" || Array.isArray(args)) return JSON.stringify(args ?? "", null, 2);
  const pairs = Object.entries(args);
  if (!pairs.length) return "{}";
  return pairs.map(([key, value]) => {
    if (typeof value === "string") return value.includes("\n") ? `${key}:\n${value}` : `${key}: ${value}`;
    return `${key}: ${JSON.stringify(value, null, 2)}`;
  }).join("\n");
}
const contentText = (content) => {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.map((block) => {
    if (typeof block === "string") return block;
    if (block?.type === "text" && typeof block.text === "string") return block.text;
    if (block?.type === "image") return "[Image attachment]";
    return "";
  }).filter(Boolean).join("\n");
};
const isDenied = (result) => {
  if (!result?.is_error) return false;
  const text = typeof result.content === "string" ? result.content : contentText(result.content);
  return text.startsWith("tool execution denied");
};

export function projection() {
  const entries = new Map();
  const settledWithoutResult = new Set();
  const pendingApprovals = new Map();
  let lastKey = 0;
  let partial;
  let trimmed = false;
  function clearPendingApprovalForTool(toolId) {
    for (const [reqId, id] of pendingApprovals) {
      if (id === toolId) pendingApprovals.delete(reqId);
    }
  }
  function hasPendingApproval(toolId) {
    for (const id of pendingApprovals.values()) {
      if (id === toolId) return true;
    }
    return false;
  }
  function put(key, row) {
    entries.set(key, row);
    if (entries.size > entryLimit) {
      entries.delete(entries.keys().next().value);
      trimmed = true;
    }
  }
  function text(kind, value, key = ++lastKey, extra) {
    if (value) put(key, {kind, text: clipped(value), ...extra});
  }
  function tool(call, result, output, forcedState, meta) {
    const id = call?.id ?? result?.tool_call_id;
    if (!id) return;
    const key = `tool:${id}`;
    const previous = entries.get(key);
    if (result) settledWithoutResult.delete(id);
    if (result || forcedState === "Running" || forcedState === "Stopped" || forcedState === "Denied") clearPendingApprovalForTool(id);
    const state = result ? (result.is_canceled ? "Stopped" : isDenied(result) ? "Denied" : result.is_error ? "Error" : "Done") :
      forcedState ? (forcedState === "Waiting for approval" && previous && ["Done", "Error", "Stopped", "Denied"].includes(previous.state) ?
        previous.state : forcedState) :
      previous?.state ?? "Running";
    const cursor = previous?.cursor !== undefined ? previous.cursor : meta?.cursor;
    const rowId = previous?.rowId !== undefined ? previous.rowId : meta?.rowId;
    put(key, {
      kind: "tool", toolId: id, name: call?.name ?? previous?.name ?? "Tool",
      args: call?.arguments === undefined ? previous?.args : clipped(formatArguments(call.arguments)),
      state,
      text: result ? plain(result.content) : clipped(((previous?.text ?? "") + (output ?? "")).slice(-textLimit)),
      ...(cursor !== undefined ? {cursor} : {}),
      ...(rowId !== undefined ? {rowId} : {}),
    });
  }
  function markDropped(deliveryId, droppedText) {
    const expected = droppedText ? clipped(droppedText) : "";
    for (const [key, row] of [...entries.entries()].reverse()) {
      if (row.kind !== "user" || row.dropped) continue;
      if ((deliveryId && row.deliveryId === deliveryId) || (!deliveryId && expected && row.text === expected)) {
        put(key, {...row, dropped: true});
        return;
      }
    }
  }
  function message(row, replaceKey, meta) {
    if (!row || row.agent_instance_id) return false;
    let replaced = false;
    const baseMeta = meta ? {
      ...(meta.cursor !== undefined ? {cursor: meta.cursor} : {}),
      ...(meta.rowId !== undefined ? {rowId: meta.rowId} : {}),
    } : undefined;
    if (row.tool_result) tool(null, row.tool_result, null, null, baseMeta);
    if (row.role === "assistant" || row.role === "user") {
      const delivery = row.role === "user" && typeof row.delivery_id === "string" ? {deliveryId: row.delivery_id} : undefined;
      const extra = baseMeta || delivery ? {...baseMeta, ...delivery} : undefined;
      for (const block of Array.isArray(row.content) ? row.content : []) {
        if (block.type === "text") {
          const key = !replaced && replaceKey !== undefined && row.role === "assistant" && block.text ? replaceKey : undefined;
          if (key !== undefined) replaced = true;
          text(row.role, block.text, key, extra);
        } else if (block.type === "tool_use") tool(block.tool_call, null, null, null, baseMeta);
        else if (block.type === "image") text(row.role, "[Image attachment]", undefined, extra);
      }
    } else if (row.event === "delivery_status" && row.status === "dropped") {
      const droppedText = contentText(row.content);
      markDropped(row.delivery_id, droppedText);
      text("notice", `Steering dropped${row.reason ? ` · ${row.reason}` : ""}${droppedText ? `\n${droppedText}` : ""}`, undefined, baseMeta);
    }
    return replaced;
  }
  function resetPartial() {
    if (partial !== undefined) entries.delete(partial);
    partial = undefined;
  }
  function settlePartial(stopped = false) {
    if (partial === undefined) return false;
    const key = partial;
    partial = undefined;
    if (stopped && entries.has(key)) {
      text("notice", "Stopped");
      return true;
    }
    return false;
  }
  function settleTools() {
    let changed = false;
    for (const [key, row] of entries) {
      if (row.kind !== "tool") continue;
      const toolId = row.toolId ?? String(key).slice(5);
      if (row.state === "Running" || (row.state === "Waiting for approval" && !hasPendingApproval(toolId))) {
        put(key, {...row, state: "Stopped"});
        settledWithoutResult.add(toolId);
        changed = true;
      }
    }
    return changed;
  }
  function settleTurn(stopped = false) {
    const partialChanged = settlePartial(stopped);
    const toolsChanged = settleTools();
    return partialChanged || toolsChanged;
  }
  function reconcileTools(messages) {
    if (!settledWithoutResult.size || !Array.isArray(messages)) return false;
    let changed = false;
    for (const row of messages) {
      const result = row?.tool_result;
      if (result && settledWithoutResult.has(result.tool_call_id)) {
        tool(null, result);
        changed = true;
      }
    }
    return changed;
  }
  function event(frame) {
    if (frame.agent_instance_id || frame.data?.agent_instance_id || frame.delegated) return;
    switch (frame.event) {
      case "user_message":
        text("user", frame.text, undefined, typeof frame.delivery_id === "string" ? {deliveryId: frame.delivery_id} : undefined);
        break;
      case "assistant_delta": {
        if (frame.kind !== "assistant" || typeof frame.delta !== "string") break;
        partial ??= ++lastKey;
        const prior = entries.get(partial)?.text ?? "";
        if (prior.length <= textLimit) text("assistant", prior + frame.delta, partial);
        break;
      }
      case "assistant_reset": resetPartial(); break;
      case "assistant_message": {
        const replaceKey = partial;
        partial = undefined;
        if (!message(frame.message, replaceKey) && replaceKey !== undefined) entries.delete(replaceKey);
        if (frame.data?.truncated === true) text("notice", "Stopped");
        break;
      }
      case "approval_request":
        if (frame.tool_call?.id) {
          if (typeof frame.request_id === "string") pendingApprovals.set(frame.request_id, frame.tool_call.id);
          tool(frame.tool_call, null, null, "Waiting for approval");
        }
        break;
      case "approval_end": {
        const resolvedId = typeof frame.request_id === "string" ? pendingApprovals.get(frame.request_id) : undefined;
        if (typeof frame.request_id === "string") pendingApprovals.delete(frame.request_id);
        const id = frame.tool_call?.id ?? resolvedId;
        const existing = id ? entries.get(`tool:${id}`) : null;
        if (existing?.state === "Waiting for approval") {
          const decision = frame.data?.decision;
          const reason = frame.reason ?? frame.data?.reason;
          if (decision === "approve" || decision === "allow") tool(frame.tool_call ?? {id}, null, null, "Running");
          else if (decision === "deny") tool(frame.tool_call ?? {id}, null, null, "Denied");
          else if (reason === "turn_canceled" || reason === "abort" || reason === "canceled" || decision === "abort") {
            tool(frame.tool_call ?? {id}, null, null, "Stopped");
            settledWithoutResult.add(id);
          }
        }
        break;
      }
      case "tool_start": tool(frame.tool_call, frame.tool_result, frame.output, "Running"); break;
      case "tool_output":
      case "tool_end": tool(frame.tool_call, frame.tool_result, frame.output); break;
      case "turn_aborted": settleTurn(true); break;
      case "served_turn_end":
      case "agent_end": settleTurn(frame.data?.reason === "aborted"); break;
      case "delivery_status": message(frame); break;
      case "error": text("notice", frame.error?.message ?? "The turn failed."); break;
    }
  }
  return {
    entries, message, event, settleTurn, settleTools, reconcileTools,
    get hasUnreconciledTools() { return settledWithoutResult.size > 0; },
    get trimmed() { return trimmed; },
    get firstEntry() { return entries.values().next().value ?? null; },
    get firstCursor() { return entries.values().next().value?.cursor ?? null; },
  };
}

// The join baseline and tail are scoped to the exact root and opaque stream.
// Status owns the pending baseline; history rows describe the past, not live authority.
export function replay(session, invalidate, updated) {
  const sessionId = session.session_id;
  let stream;
  let seq;
  let waiting = [];
  let overflow = false;
  let pendingBytes = 0;
  const approvals = new Map();
  const resolutions = session.approvalResolutions ??= new Map();
  function recordResolution(row) {
    const id = row?.request_id;
    const decision = row?.data?.decision;
    if (typeof id !== "string" || !id || typeof decision !== "string") return;
    resolutions.delete(id);
    resolutions.set(id, decision);
    while (resolutions.size > 64) resolutions.delete(resolutions.keys().next().value);
  }
  function approval(row) {
    const id = row.request_id;
    if (typeof id !== "string" || !id) return;
    if (row.event === "approval_end") {
      approvals.delete(id);
      recordResolution(row);
    } else if ((row.event === undefined || row.event === "approval_request") && (approvals.has(id) || approvals.size < 64)) {
      approvals.set(id, row);
    }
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
    if (frame.event === "approval_request" || frame.event === "approval_end") {
      approval(frame);
      if (typeof frame.request_id === "string" && frame.request_id) session.lastApprovalId = frame.request_id;
    }
    session.transcript.event(frame);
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
      for (const row of page.messages) {
        if (row?.event === "approval_end") recordResolution(row);
      }
      for (const request of page.status.pending_approvals ?? []) approval(request);
      for (const request of approvals.values()) {
        if (!request.agent_instance_id && !request.delegated && request.tool_call) {
          session.transcript.event({event: "approval_request", ...request});
        }
      }
      const buffered = waiting;
      waiting = null;
      if (overflow) {
        stream = undefined;
        invalidate();
      } else for (const frame of buffered) receive(frame);
    },
    pendingApprovals: approvals,
  };
}

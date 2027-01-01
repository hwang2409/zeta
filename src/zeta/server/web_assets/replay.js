// One chronological root projection. A child view will need its own projection and stream.
import {buildToolDiff} from "./diff.js";
import {summarizeToolCall} from "./tool-summary.js";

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
export const contentText = (content) => {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.map((block) => {
    if (typeof block === "string") return block;
    if (block?.type === "text" && typeof block.text === "string") return block.text;
    if (block?.type === "image") return "[Image attachment]";
    return "";
  }).filter(Boolean).join("\n");
};
// Live `error` frames and history `failed_turn` rows render the same bounded notice.
const turnErrorText = (error) => typeof error?.message === "string" && error.message ? error.message.slice(0, 1000) : "The turn failed.";
const isDenied = (result) => {
  if (!result?.is_error) return false;
  const text = typeof result.content === "string" ? result.content : contentText(result.content);
  return text.startsWith("tool execution denied");
};

const maxToolNames = 512;
export function rememberToolName(toolNames, id, name) {
  if (!toolNames || !id || typeof name !== "string" || !name || name === "Tool") return;
  toolNames.delete(id);
  toolNames.set(id, name);
  while (toolNames.size > maxToolNames) toolNames.delete(toolNames.keys().next().value);
}

export function staticSettleState(row) {
  if (row?.event === "served_turn_end") return row.data?.reason === "user_stop" ? "Stopped" : "Done";
  if (row?.event === "turn_aborted") return "Stopped";
  return null;
}

export function projection(toolNames = null, {fidelity = false} = {}) {
  const entries = new Map();
  const settledWithoutResult = new Set();
  const pendingApprovals = new Map();
  let lastKey = 0;
  let lastGroup = 0;
  let partial;
  let trimmed = false;
  // The newest turn outcome on this projection was a failure.
  let failed = false;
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
  function markSettledWithoutResult(id) {
    if (!id) return;
    settledWithoutResult.delete(id);
    settledWithoutResult.add(id);
    while (settledWithoutResult.size > entryLimit) {
      settledWithoutResult.delete(settledWithoutResult.keys().next().value);
    }
  }
  function evictEntry(key) {
    const row = entries.get(key);
    entries.delete(key);
    if (row?.kind === "tool") {
      const evictedId = row.toolId ?? String(key).slice(5);
      settledWithoutResult.delete(evictedId);
      clearPendingApprovalForTool(evictedId);
    }
    return row;
  }
  function hasOtherGroup(groupKey) {
    for (const row of entries.values()) {
      if (row.groupKey !== groupKey) return true;
    }
    return false;
  }
  function put(key, row) {
    entries.set(key, row);
    if (entries.size > entryLimit) {
      const evicted = evictEntry(entries.keys().next().value);
      trimmed = true;
      const evictedGroup = evicted?.groupKey;
      if (evictedGroup !== undefined && hasOtherGroup(evictedGroup)) {
        while (entries.size > 1) {
          const headKey = entries.keys().next().value;
          if (entries.get(headKey)?.groupKey !== evictedGroup) break;
          evictEntry(headKey);
        }
      }
    }
  }
  function text(kind, value, key = ++lastKey, extra) {
    if (value) put(key, {kind, text: clipped(value), ...extra});
  }
  function fidelityFields(call, result, previous, state, name) {
    if (!fidelity) return {};
    const rawArgs = call?.arguments !== undefined ? call.arguments : previous?.rawArgs;
    const argumentsTruncated = typeof call?.arguments_truncated === "boolean" ?
      call.arguments_truncated : Boolean(previous?.argumentsTruncated);
    const hasResult = Boolean(result || previous?.hasResult);
    const structuredContent = result ? (result.structured_content ?? null) : (previous?.structuredContent ?? null);
    const isError = result ? Boolean(result.is_error) : Boolean(previous?.isError);
    const isCanceled = result ? Boolean(result.is_canceled) : Boolean(previous?.isCanceled);
    const diff = buildToolDiff({
      name, args: rawArgs, structured: structuredContent, hasResult, isError, isCanceled, state, argumentsTruncated,
    });
    return {rawArgs, argumentsTruncated, hasResult, structuredContent, isError, isCanceled, diff};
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
    const explicitName = (typeof call?.name === "string" && call.name) ||
      (typeof result?.tool_name === "string" && result.tool_name) ||
      (typeof result?.name === "string" && result.name) ||
      (typeof meta?.toolName === "string" && meta.toolName) ||
      "";
    if (explicitName) rememberToolName(toolNames, id, explicitName);
    const name = explicitName ||
      (previous?.name && previous.name !== "Tool" ? previous.name : "") ||
      toolNames?.get(id) ||
      "Tool";
    const cursor = previous?.cursor !== undefined ? previous.cursor : meta?.cursor;
    const rowId = previous?.rowId !== undefined ? previous.rowId : meta?.rowId;
    const groupKey = previous?.groupKey !== undefined ? previous.groupKey : meta?.groupKey;
    const args = call?.arguments === undefined ? previous?.args : clipped(formatArguments(call.arguments));
    // An approval request that carries no arguments has none on any page either.
    const argsUnavailable = args === undefined && Boolean(meta?.approval || previous?.argsUnavailable);
    put(key, {
      kind: "tool", toolId: id, name, args,
      ...(argsUnavailable ? {argsUnavailable} : {}),
      summary: summarizeToolCall(name, call?.arguments, result, previous?.summary ?? ""),
      state,
      text: result ? plain(result.content) : clipped(((previous?.text ?? "") + (output ?? "")).slice(-textLimit)),
      ...fidelityFields(call, result, previous, state, name),
      ...(cursor !== undefined ? {cursor} : {}),
      ...(rowId !== undefined ? {rowId} : {}),
      ...(groupKey !== undefined ? {groupKey} : {}),
    });
  }
  function markDropped(deliveryId) {
    if (typeof deliveryId !== "string" || !deliveryId) return;
    for (const [key, row] of [...entries.entries()].reverse()) {
      if (row.kind !== "user" || row.dropped) continue;
      if (row.deliveryId === deliveryId) {
        entries.set(key, {...row, dropped: true});
        return;
      }
    }
  }
  function message(row, replaceKey, meta) {
    if (!row || row.agent_instance_id) return false;
    let replaced = false;
    const rowId = meta?.rowId ?? (typeof row.id === "string" && row.id ? row.id : undefined);
    const groupKey = meta?.groupKey ?? meta?.cursor ?? (rowId ? `row:${rowId}` : `msg:${++lastGroup}`);
    const baseMeta = {
      ...(meta?.cursor !== undefined ? {cursor: meta.cursor} : {}),
      ...(rowId !== undefined ? {rowId} : {}),
      groupKey,
    };
    if (row.tool_result) tool(null, row.tool_result, null, null, baseMeta);
    if (row.role === "assistant" || row.role === "user") {
      const delivery = row.role === "user" && typeof row.delivery_id === "string" ? {deliveryId: row.delivery_id} : undefined;
      const extra = delivery ? {...baseMeta, ...delivery} : baseMeta;
      const blocks = Array.isArray(row.content) ? row.content : [];
      let pendingText = "";
      let pendingIdx = -1;
      function flushText() {
        if (!pendingText) return;
        const stableKey = rowId ? `row:${rowId}:${pendingIdx}` :
          (delivery ? `delivery:${delivery.deliveryId}:${pendingIdx}` : undefined);
        const useReplace = !replaced && replaceKey !== undefined && row.role === "assistant";
        const key = useReplace ? replaceKey : stableKey;
        if (useReplace) replaced = true;
        text(row.role, pendingText, key, extra);
        pendingText = "";
        pendingIdx = -1;
      }
      for (let idx = 0; idx < blocks.length; idx++) {
        const block = blocks[idx];
        if (block?.type === "text") {
          if (typeof block.text === "string" && block.text) {
            if (pendingIdx === -1) pendingIdx = idx;
            pendingText += block.text;
          }
        } else if (block?.type === "tool_use") {
          flushText();
          tool(block.tool_call, null, null, null, baseMeta);
        } else if (block?.type === "image") {
          flushText();
          const stableKey = rowId ? `row:${rowId}:${idx}` :
            (delivery ? `delivery:${delivery.deliveryId}:${idx}` : undefined);
          text(row.role, "[Image attachment]", stableKey, extra);
        }
      }
      flushText();
      // Same rule as the TUI: the newest user or assistant row decides, so a later reply clears a failed turn.
      failed = Boolean(row.failed_turn);
      if (failed) text("notice", turnErrorText(row.failed_turn), rowId ? `row:${rowId}:failed` : undefined, baseMeta);
    } else if (row.event === "delivery_status" && row.status === "dropped") {
      const droppedText = contentText(row.content);
      markDropped(row.delivery_id);
      const droppedKey = rowId ? `row:${rowId}:dropped` :
        (typeof row.delivery_id === "string" && row.delivery_id ? `delivery:${row.delivery_id}:dropped` : undefined);
      text("notice", `Steering dropped${row.reason ? ` · ${row.reason}` : ""}${droppedText ? `\n${droppedText}` : ""}`,
        droppedKey, droppedText ? {...baseMeta, droppedText} : baseMeta);
    } else if (row.event === "served_turn_end" && row.data?.reason === "user_stop") {
      failed = false;
      const stoppedKey = rowId ? `row:${rowId}:stopped` : undefined;
      text("notice", "Stopped", stoppedKey, baseMeta);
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
        entries.set(key, {...row, state: "Stopped", ...(fidelity ? {diff: null} : {})});
        markSettledWithoutResult(toolId);
        changed = true;
      }
    }
    return changed;
  }
  function settleStaticTools(fallbackState = "Done", {keepIds = null} = {}) {
    let changed = false;
    for (const [key, row] of entries) {
      if (row.kind !== "tool" || row.state !== "Running") continue;
      const toolId = row.toolId ?? String(key).slice(5);
      if (keepIds?.has(toolId)) continue;
      entries.set(key, {...row, state: fallbackState});
      changed = true;
    }
    return changed;
  }
  function settleTurn(stopped = false) {
    const partialChanged = settlePartial(stopped);
    const toolsChanged = settleTools();
    return partialChanged || toolsChanged;
  }
  function reconcileTools(messages, {clearIds = null} = {}) {
    for (const id of [...settledWithoutResult]) {
      if (!entries.has(`tool:${id}`)) settledWithoutResult.delete(id);
    }
    if (!settledWithoutResult.size || !Array.isArray(messages)) {
      if (clearIds) for (const id of clearIds) settledWithoutResult.delete(id);
      return false;
    }
    let changed = false;
    for (const row of messages) {
      const result = row?.tool_result;
      if (result && settledWithoutResult.has(result.tool_call_id) && entries.has(`tool:${result.tool_call_id}`)) {
        tool(null, result);
        changed = true;
      }
    }
    if (clearIds) {
      for (const id of clearIds) settledWithoutResult.delete(id);
    }
    return changed;
  }
  function resolveToolNames(names = toolNames) {
    if (!names?.size) return false;
    let changed = false;
    for (const [key, row] of entries) {
      if (row.kind !== "tool" || (row.name && row.name !== "Tool")) continue;
      const resolved = names.get(row.toolId ?? String(key).slice(5));
      if (resolved) {
        const result = row.structuredContent ? {structured_content: row.structuredContent} : null;
        entries.set(key, {
          ...row, name: resolved,
          summary: summarizeToolCall(resolved, row.rawArgs, result, row.summary ?? ""),
          ...fidelityFields(null, null, row, row.state, resolved),
        });
        changed = true;
      }
    }
    return changed;
  }
  function event(frame) {
    if (frame.agent_instance_id || frame.data?.agent_instance_id || frame.delegated) return;
    switch (frame.event) {
      case "agent_start":
      case "turn_start": failed = false; break;
      case "user_message": {
        failed = false;
        const deliveryId = typeof frame.delivery_id === "string" && frame.delivery_id ? frame.delivery_id : undefined;
        text("user", frame.text, deliveryId ? `delivery:${deliveryId}` : undefined, deliveryId ? {deliveryId} : undefined);
        break;
      }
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
          tool(frame.tool_call, null, null, "Waiting for approval", {approval: true});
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
            markSettledWithoutResult(id);
          }
        }
        break;
      }
      case "tool_start": tool(frame.tool_call, frame.tool_result, frame.output, "Running"); break;
      case "tool_output":
      case "tool_end": tool(frame.tool_call, frame.tool_result, frame.output); break;
      case "turn_aborted": settleTurn(true); break;
      case "served_turn_end":
      case "agent_end": settleTurn(frame.data?.reason === "aborted" || frame.data?.reason === "user_stop"); break;
      case "delivery_status": message(frame); break;
      case "error": {
        // The failed row is stored before the live error frame, so a join between them gets both: show it once.
        // A new turn (turn_start or agent_start) clears `failed`, so a repeat failure still shows.
        const notice = turnErrorText(frame.error);
        const [tailKey, tail] = [...entries].at(-1) ?? [];
        if (!(failed && String(tailKey).endsWith(":failed") && tail.text === clipped(notice))) text("notice", notice);
        failed = true;
        break;
      }
    }
  }
  return {
    entries, message, event, settleTurn, settleTools, settleStaticTools, reconcileTools, resolveToolNames,
    unreconciledToolIds() { return [...settledWithoutResult]; },
    get hasUnreconciledTools() { return settledWithoutResult.size > 0; },
    get trimmed() { return trimmed; },
    get failed() { return failed; },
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

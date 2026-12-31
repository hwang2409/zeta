// Page-memory drafts and delivery records are independent of pane and transport.
const contentText = (content) => {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.map((block) => {
    if (typeof block === "string") return block;
    if (block?.type === "text" && typeof block.text === "string") return block.text;
    return "";
  }).filter(Boolean).join("\n");
};

export function deliveries(refresh) {
  const drafts = new Map();
  const limit = 32;
  function draft(id) {
    if (!drafts.has(id)) {
      if (drafts.size >= limit) {
        const empty = [...drafts].find(([, value]) => !value.text && !value.pending);
        if (!empty) return null;
        drafts.delete(empty[0]);
      }
      drafts.set(id, {text: "", revision: 0, notice: "", steers: new Map()});
    }
    return drafts.get(id);
  }
  function rememberSteer(value, record) {
    value.steers.delete(record.id);
    value.steers.set(record.id, record.text);
    while (value.steers.size > limit) value.steers.delete(value.steers.keys().next().value);
  }
  function matchesPending(row, record) {
    return row.delivery_id === record.id;
  }
  function restoreIfEmpty(value, text) {
    if (!value.text && text) {
      value.text = text;
      value.revision++;
      return true;
    }
    return false;
  }
  function settle(value, record, status) {
    if (value.pending !== record) return;
    if (status === "queued") {
      value.pending = null;
      if (value.revision === record.revision) value.text = "";
      rememberSteer(value, record);
      value.notice = "Steer accepted.";
    } else if (status === "delivered") {
      value.pending = null;
      value.steers.delete(record.id);
      if (value.revision === record.revision) value.text = "";
      value.notice = record.method === "send" ? "Message accepted." : "Steer delivered.";
    } else if (status === "dropped") {
      value.pending = null;
      value.steers.delete(record.id);
      const restored = restoreIfEmpty(value, record.text);
      value.notice = restored ? "Steer dropped. Restored to draft." :
        value.revision === record.revision ? "Steer dropped. Draft kept." : "Steer dropped.";
    } else if (status === "unknown") {
      value.pending = null;
      value.notice = "Not accepted. Draft kept; submit again if still needed.";
    } else if (status === "unconfirmed") {
      value.pending = null;
      value.notice = "Delivery not confirmed. Draft kept; resend if still needed.";
    } else {
      record.state = "uncertain";
      value.notice = record.owner ?
        "Delivery could not be confirmed. No message was resent." :
        "Delivery not confirmed yet; it will show in the transcript if it was delivered.";
    }
    refresh();
  }
  function dropRemembered(value, deliveryId) {
    const text = value.steers.get(deliveryId);
    value.steers.delete(deliveryId);
    const restored = restoreIfEmpty(value, text);
    value.notice = restored ? "Steer dropped. Restored to draft." : "Steer dropped.";
    refresh();
  }
  const acceptedNotice = (notice) => notice === "Message accepted." || notice === "Steer accepted.";
  return {
    draft,
    event(id, frame, {owner = false} = {}) {
      let value = drafts.get(id);
      if (!value && !(owner && frame.event === "delivery_status" && frame.status === "dropped")) return;
      const record = value?.pending;
      if (record && typeof frame.delivery_id === "string" && frame.delivery_id === record.id) {
        if (frame.event === "delivery_status") settle(value, record, frame.status);
        else if (frame.event === "user_message") settle(value, record, record.method === "send" ? "delivered" : "queued");
        return;
      }
      if (typeof frame.delivery_id === "string" && frame.event === "delivery_status" && value?.steers.has(frame.delivery_id)) {
        if (frame.status === "dropped") dropRemembered(value, frame.delivery_id);
        else if (frame.status === "delivered") value.steers.delete(frame.delivery_id);
      } else if (owner && frame.event === "delivery_status" && frame.status === "dropped") {
        const droppedText = contentText(frame.content);
        if (droppedText) {
          value ??= draft(id);
          if (value) {
            const restored = restoreIfEmpty(value, droppedText);
            value.notice = restored ? "Steer dropped. Restored to draft." : "Steer dropped.";
            refresh();
          }
        }
      }
      if (value && ["agent_end", "turn_aborted", "served_turn_end"].includes(frame.event) && !value.pending && acceptedNotice(value.notice)) {
        value.notice = "";
        refresh();
      }
    },
    copyToDraft(id, text) {
      if (!id || !text) return false;
      const value = drafts.get(id) ?? draft(id);
      if (!value || value.pending) return false;
      value.text = text;
      value.revision++;
      value.notice = "Dropped steer copied to draft.";
      refresh();
      return true;
    },
    turnEnded(id) {
      const value = drafts.get(id);
      if (value && !value.pending && acceptedNotice(value.notice)) {
        value.notice = "";
        refresh();
      }
    },
    reconcile(id, messages, {checkPending = false, idle = false} = {}) {
      const value = drafts.get(id);
      if (!value || !Array.isArray(messages)) return;
      for (const row of messages) {
        if (!row || row.agent_instance_id) continue;
        if (checkPending && value.pending?.state === "uncertain" && matchesPending(row, value.pending)) {
          if (row.role === "user") settle(value, value.pending, "delivered");
          else if (row.event === "delivery_status" && ["delivered", "dropped"].includes(row.status)) {
            settle(value, value.pending, row.status);
          }
        } else if (typeof row.delivery_id === "string" && value.steers.has(row.delivery_id)) {
          if (row.role === "user" || (row.event === "delivery_status" && row.status === "delivered")) {
            value.steers.delete(row.delivery_id);
          } else if (row.event === "delivery_status" && row.status === "dropped") {
            dropRemembered(value, row.delivery_id);
          }
        }
      }
      if (checkPending && idle && value.pending?.state === "uncertain") settle(value, value.pending, "unconfirmed");
    },
    conclude(id, record) {
      const value = drafts.get(id);
      if (value?.pending && value.pending === record && record.state === "uncertain") {
        settle(value, record, "unconfirmed");
      }
    },
    async submit(target, value, method) {
      const record = {
        id: crypto.randomUUID(), revision: value.revision, method, text: value.text,
        state: "sending", owner: target.owner !== false,
      };
      value.pending = record;
      value.notice = method === "send" ? "Sending…" : "Submitting steer…";
      refresh();
      try {
        const result = await target.rpc.call(method, {session_id: target.id, text: value.text, delivery_id: record.id});
        if (result?.accepted !== true || (method === "send" && result.session_id !== target.id)) {
          settle(value, record, null);
          return false;
        }
        settle(value, record, method === "send" ? "delivered" : "queued");
        return true;
      } catch (error) {
        // Only errors known to precede delivery release the submission lock.
        if (value.pending !== record) return false;
        if ([-32601, -32602, -32003, -32004, -32008].includes(error.code)) {
          value.pending = null;
          value.notice = error.code === -32004 ? "Turn state changed. Draft kept." : "Message refused. Draft kept.";
          refresh();
        } else settle(value, record, null);
        return false;
      }
    },
    async check(target, value) {
      const entry = value ?? drafts.get(target.id);
      const record = entry?.pending;
      if (!record || record.state !== "uncertain") return;
      record.state = "checking";
      refresh();
      try {
        const receipt = await target.rpc.call("delivery_status", {delivery_id: record.id});
        settle(entry, record, receipt?.delivery_id === record.id ?
          (receipt.status === "evicted" ? receipt.outcome : receipt.status) : null);
      } catch {
        settle(entry, record, null);
      }
    },
  };
}

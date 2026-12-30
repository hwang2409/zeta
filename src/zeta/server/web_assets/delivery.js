// Page-memory drafts and delivery records are independent of pane and transport.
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
      drafts.set(id, {text: "", revision: 0, notice: ""});
    }
    return drafts.get(id);
  }
  function settle(value, record, status) {
    if (value.pending !== record) return;
    if (status === "queued") {
      record.state = "queued";
      value.notice = "Steer queued for the next safe point.";
    } else if (status === "delivered") {
      value.pending = null;
      if (value.revision === record.revision) value.text = "";
      value.notice = record.method === "send" ? "Message accepted." : "Steer delivered.";
    } else if (status === "dropped" || status === "unknown") {
      value.pending = null;
      value.notice = status === "dropped" ? "Steer dropped. Draft kept." : "Not accepted. Draft kept; submit again if still needed.";
    } else {
      record.state = "uncertain";
      value.notice = "Delivery could not be confirmed. No message was resent.";
    }
    refresh();
  }
  return {
    draft,
    event(id, frame) {
      const value = drafts.get(id);
      const record = value?.pending;
      if (!record || frame.delivery_id !== record.id) return;
      if (frame.event === "delivery_status") settle(value, record, frame.status);
      if (frame.event === "user_message" && record.method === "send") settle(value, record, "delivered");
    },
    async submit(target, value, method) {
      const record = {id: crypto.randomUUID(), revision: value.revision, method, state: "sending"};
      value.pending = record;
      value.notice = method === "send" ? "Sending…" : "Submitting steer…";
      refresh();
      try {
        const result = await target.rpc.call(method, {session_id: target.id, text: value.text, delivery_id: record.id});
        if (result?.accepted !== true || (method === "send" && result.session_id !== target.id)) settle(value, record, null);
        else settle(value, record, method === "send" ? "delivered" : "queued");
      } catch (error) {
        // Only errors known to precede delivery release the submission lock.
        if (value.pending !== record) return;
        if ([-32601, -32602, -32003, -32004, -32008].includes(error.code)) {
          value.pending = null;
          value.notice = error.code === -32004 ? "Turn state changed. Draft kept." : "Message refused. Draft kept.";
          refresh();
        } else settle(value, record, null);
      }
    },
    async check(target, value) {
      const record = value?.pending;
      if (!record || !["uncertain", "queued"].includes(record.state)) return;
      record.state = "checking";
      refresh();
      try {
        const receipt = await target.rpc.call("delivery_status", {delivery_id: record.id});
        settle(value, record, receipt?.delivery_id === record.id ?
          (receipt.status === "evicted" ? receipt.outcome : receipt.status) : null);
      } catch {
        settle(value, record, null);
      }
    },
  };
}

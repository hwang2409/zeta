import {$} from "./transcript.js";

const methods = ["approve", "deny"];
const make = (tag, text) => Object.assign(document.createElement(tag), {textContent: text});

export function approvalView(reconcile) {
  const cards = new Map();
  const list = $("approval-cards");
  const status = $("approval-status");
  let scope;
  let notice = "";

  async function decide(card, method) {
    const {root, link, pending, writable} = scope;
    const id = card.row.request_id;
    if (!writable || cards.get(id) !== card || pending?.get(id) !== card.row ||
        card.waiting || card.row.resolution_pending || !link.requests.includes(method)) return;
    const row = card.row;
    card.waiting = true;
    buttons(card);
    status.textContent = notice = "Recording decision…";
    // This socket is attached to exactly one root for its lifetime. Approve/deny
    // take the wire request ID, not a tool-call ID or a session_id parameter.
    const current = () => scope.root === root && scope.link === link;
    try {
      const ack = await link.rpc.call(method, {request_id: id});
      if (ack?.accepted !== true || ack.request_id !== id || ack.decision !== method) throw new Error();
      if (current()) {
        status.textContent = notice = method === "approve" ? "Approval recorded." : "Denial recorded.";
        if (scope.pending?.get(id) === row) await reconcile(root, link);
      }
    } catch (error) {
      if (!current()) return;
      status.textContent = notice = error.code === -32006 ? "Request already resolved or expired. Checking live state…" :
        "Decision not confirmed. Checking live state…";
      await reconcile(root, link);
      if (current()) {
        status.textContent = notice = error.code === -32006 ? "Request already resolved or expired." :
          "Decision not confirmed. Check the current requests before trying again.";
        // Do not re-enable an uncertain request from the old snapshot.
        if (scope.pending?.get(id) === row) buttons(card);
      }
    }
  }
  function buttons(card) {
    const {writable, link} = scope;
    for (const [i, method] of methods.entries()) {
      card.controls[i].disabled = !writable || !link?.requests.includes(method) || card.waiting || Boolean(card.row.resolution_pending);
    }
    card.state.textContent = card.row.resolution_pending ? "Serve is recording a decision." : "";
  }
  function create(row) {
    const item = make("li", "");
    const title = make("strong", String(row.tool_call?.name ?? "Tool request"));
    const meta = make("p", `${row.delegated || row.agent_instance_id ? "Delegated · " : ""}${row.request_id}`);
    meta.className = "meta";
    const detail = document.createElement("details");
    detail.open = true;
    detail.append(make("summary", "Request details"));
    if (row.label) detail.append(make("pre", row.label));
    const args = row.tool_call?.arguments;
    if (args !== undefined) detail.append(make("pre", typeof args === "string" ? args : JSON.stringify(args, null, 2)));
    const actions = document.createElement("div");
    actions.className = "actions";
    const controls = [make("button", "Approve once"), make("button", "Deny")];
    const state = make("p", "");
    state.className = "help";
    const card = {row, item, controls, state, waiting: false};
    controls.forEach((button, i) => {
      button.type = "button";
      button.onclick = () => void decide(card, methods[i]);
    });
    actions.append(...controls);
    item.append(title, meta, detail, actions, state);
    return card;
  }
  return (next) => {
    if (scope?.root !== next.root || scope?.link !== next.link) notice = "";
    scope = next;
    const {pending, writable} = next;
    for (const [id, card] of cards) {
      if (pending?.get(id) === card.row) continue;
      if (card.item.contains(document.activeElement)) $("session-title").focus();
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
    status.textContent = notice;
    $("approval-panel").hidden = !cards.size && !notice && !next.truncated;
    $("approval-help").textContent = [
      cards.size && !writable ? (next.readOnly ? "Read-only. Join live work or resume this session to decide." : "Updating live state…") : "",
      next.truncated ? "Serve limited this list. Reload the transcript to check for more requests." : "",
    ].filter(Boolean).join(" ");
  };
}

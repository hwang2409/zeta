import {$} from "./transcript.js";

export const inboxFeatures = ["state_read_v1", "project_writes_v1", "inbox_reply_to_v1"];
const text = (tag, value) => Object.assign(document.createElement(tag), {textContent: value});
const hexId = (value) => typeof value === "string" && /^[a-f0-9]{32}$/.test(value);
const has = (link, method, feature) => link?.requests.includes(method) && (!feature || link.features.includes(feature));

export function inboxView() {
  const panel = $("project-inbox");
  const projects = $("inbox-project");
  const filter = $("inbox-filter");
  const rows = $("inbox-rows");
  const notice = $("inbox-status");
  const more = $("inbox-more");
  const form = $("inbox-compose");
  const body = $("inbox-body");
  const detail = $("inbox-detail");
  const methods = {message: "project_inbox_send", reply: "slash_run", dismiss: "slash_run"};
  let connection, owner, draft, detailRow, cursor, projectCursor;
  let listEpoch = 0;
  let projectLoading = false;

  function availability(operation, row) {
    if (!owner) return "Open a session as owner to write. Observers and live participants can only read here.";
    if (operation === "message") {
      if (!owner.project) return "Open a session assigned to a project to send project messages.";
      if (!has(owner.link, methods.message, "project_writes_v1")) return "Serve did not negotiate project inbox writes.";
      if (row && !owner.link.features.includes("inbox_reply_to_v1")) return "Serve did not negotiate reply correlation.";
      return "";
    }
    if (!row) return "No attention item selected.";
    if (!has(owner.link, "slash_run")) return "Serve did not negotiate decisions commands.";
    if (owner.project !== row.project_id && row.requires_action !== true) return "Open an owner session in this project to act on this FYI.";
    if (!owner.idle) return "Wait for this session to become idle to use a decisions command.";
    return "";
  }

  function controls() {
    $("inbox-compose-toggle").disabled = !projects.value;
    const current = draft;
    if (!current) return;
    for (const operation of Object.keys(methods)) {
      const button = $(`inbox-${operation}`);
      const hidden = operation !== "message" && (!current.row || (operation === "dismiss" && current.row.kind === "decision"));
      button.hidden = hidden;
      button.disabled = hidden || current.sending || Boolean(availability(operation, current.row)) || Boolean(current.uncertain && operation !== "message");
    }
    const reasons = [availability("message", current.row), current.row && availability("reply", current.row)];
    for (const id of ["inbox-kind", "inbox-title", "inbox-body"]) $(id).disabled = current.sending || Boolean(current.uncertain);
    $("inbox-write-help").textContent = [...new Set(reasons.filter(Boolean))].join(" ");
    $("inbox-write-sender").textContent = owner ? `Sending as session ${owner.id}` : "No owner session attached";
  }

  function clearDraft() {
    draft = undefined;
    form.hidden = true;
    for (const id of ["inbox-kind", "inbox-title", "inbox-body"]) $(id).disabled = false;
    $("inbox-write-status").textContent = "";
    $("inbox-write-help").textContent = "";
  }

  function compose(row) {
    draft = {project: projects.value, row, sender: owner?.link, sending: false};
    form.reset();
    for (const id of ["inbox-kind", "inbox-title", "inbox-body"]) $(id).disabled = false;
    $("inbox-feedback").textContent = "";
    $("inbox-message-fields").hidden = Boolean(row);
    $("inbox-title").required = !row;
    $("inbox-kind").value = row ? "reply" : "info";
    $("inbox-title").value = row ? (row.title?.trim() ? `Re: ${row.title}` : "Re: attention item") : "";
    $("inbox-compose-title").textContent = row ? `Reply to ${row.title}` : "Send project message";
    $("inbox-message").textContent = row ? "Send correlated message" : "Send message";
    $("inbox-write-status").textContent = "";
    $("inbox-correlation").hidden = !row;
    form.hidden = false;
    controls();
    (row ? body : $("inbox-title")).focus();
  }

  async function readBody(row, button) {
    const link = connection;
    const project = projects.value;
    if (row.project_id !== project) return;
    detailRow = row;
    detail.hidden = false;
    detail.replaceChildren(text("p", "Loading message…"));
    if (!has(link, "state_inbox_detail", "state_read_v1")) {
      detail.replaceChildren(text("p", "Message bodies require controller access."));
      return;
    }
    try {
      const response = await link.rpc.call("state_inbox_detail", {project_id: project, message_id: row.message_id});
      if (connection !== link || project !== projects.value || detailRow !== row) return;
      if (response?.message?.message_id !== row.message_id || response.message.project_id !== project) throw new Error();
      const close = text("button", "Close message");
      close.type = "button";
      close.onclick = () => { detail.hidden = true; detailRow = undefined; button.focus(); };
      detail.replaceChildren(text("h4", row.summary), text("pre", response.body), close);
      if (response.truncated) detail.append(text("p", "Serve returned a truncated body."));
    } catch {
      if (connection === link && detailRow === row) detail.replaceChildren(text("p", "Message body unavailable. Refresh the inbox and try again."));
    }
  }

  function item(row, mode) {
    const entry = document.createElement("li");
    const isInbox = mode === "inbox";
    const title = isInbox ? row.summary : row.title;
    const itemStatus = `${row.kind} · ${row.status}` + (isInbox ? ` · ${row.sender}` : ` · ${row.session_id}`);
    const meta = text("p", itemStatus);
    meta.className = "meta";
    entry.append(text("strong", title), meta);
    if (row.resolved_by?.message_id) entry.append(text("p", `Closed by message ${row.resolved_by.message_id}`));
    if ((isInbox && hexId(row.message_id)) || (!isInbox && row.status === "open" && hexId(row.attention_id))) {
      const button = text("button", isInbox ? "Read message" : "Review actions");
      button.type = "button";
      button.setAttribute("aria-label", `${button.textContent}: ${title}`);
      button.onclick = () => isInbox ? void readBody(row, button) : compose(row);
      entry.append(button);
    }
    return entry;
  }

  async function load(append = false) {
    const link = connection;
    const project = projects.value;
    const mode = filter.value;
    const epoch = ++listEpoch;
    if (!append) {
      rows.replaceChildren();
      detail.hidden = true;
      detailRow = cursor = undefined;
    }
    more.hidden = true;
    controls();
    if (!panel.open || !project) { notice.textContent = "Choose a project."; return; }
    const method = mode === "inbox" ? "state_inbox" : "state_attention";
    if (!has(link, method, "state_read_v1")) { notice.textContent = "This view is unavailable on this connection."; return; }
    const params = {project_id: project, limit: 20};
    if (mode !== "inbox") Object.assign(params, mode === "done" ? {status: "done"} : {list: mode});
    if (append) params.cursor = cursor;
    notice.textContent = "Loading…";
    try {
      const page = await link.rpc.call(method, params);
      if (connection !== link || epoch !== listEpoch) return;
      rows.append(...page.items.filter((row) => row.project_id === project).map((row) => item(row, mode)));
      cursor = page.next_cursor;
      more.hidden = !cursor;
      notice.textContent = rows.children.length ? `${rows.children.length} shown${cursor ? " · more available" : ""}` : "No items in this view.";
    } catch {
      if (connection === link && epoch === listEpoch) notice.textContent = "Could not load this view. Refresh to try again.";
    }
  }

  async function loadProjects() {
    const link = connection;
    if (!link || projectLoading || projectCursor === null) return;
    const button = $("inbox-project-more");
    projectLoading = button.disabled = true;
    button.hidden = true;
    try {
      const page = await link.rpc.call("state_projects", {limit: 50, ...(projectCursor && {cursor: projectCursor})});
      if (connection !== link) return;
      for (const row of page.items) projects.add(new Option(row.name, row.project_id));
      projectCursor = page.next_cursor;
      button.hidden = !projectCursor;
      if (projects.options.length === 1) notice.textContent = "No projects available.";
    } catch {
      if (connection === link) {
        notice.textContent = "Could not load projects. Use More projects to retry.";
        button.hidden = false;
      }
    } finally {
      if (connection === link) projectLoading = button.disabled = false;
    }
  }

  async function submit(operation) {
    const entry = draft;
    const sender = owner;
    if (!entry || entry.sending || entry.project !== projects.value || entry.sender !== sender?.link ||
        availability(operation, entry.row) || (entry.row && entry.row.project_id !== entry.project)) return;
    const row = entry.row;
    let params;
    if (operation === "message") {
      if (!entry.uncertain && (!form.reportValidity() || !$("inbox-title").value.trim())) return;
      params = entry.uncertain ?? {project_id: entry.project, mutation: {
        kind: $("inbox-kind").value, title: $("inbox-title").value, body: body.value,
        delivery_id: crypto.randomUUID(), ...(row && {in_reply_to: row.attention_id}),
      }};
    } else {
      if (!hexId(row?.attention_id) || row.status !== "open" || entry.uncertain ||
          (operation === "dismiss" && row.kind === "decision")) return;
      if (operation === "reply") {
        const reply = body.value.trim();
        if (!reply) { body.focus(); $("inbox-write-status").textContent = "Enter reply text."; return; }
        params = {session_id: sender.id, text: `/decisions batch ${JSON.stringify([{id: row.attention_id, reply}])}`};
      } else {
        params = {session_id: sender.id, text: `/decisions dismiss ${row.attention_id}`};
      }
    }
    const receipt = $("inbox-write-status");
    entry.sending = true;
    controls();
    receipt.textContent = "Submitting…";
    try {
      const result = await sender.link.rpc.call(methods[operation], params);
      if (draft !== entry) return;
      if (operation === "message") {
        if (!hexId(result?.data?.message_id) || typeof result.data.pending !== "boolean") throw new Error();
        notice.textContent = result.data.pending ? "Message saved for later delivery. Do not resend." : `Message sent · ${result.data.message_id}`;
      } else if (operation === "reply") {
        if (result?.kind !== "output" || result.text !== "replied to 1 attention item(s)") {
          receipt.textContent = (result?.kind === "output" && result.text) || "Decision not confirmed. Check the current attention list.";
          return;
        }
        notice.textContent = result.text;
      } else {
        notice.textContent = result?.kind === "output" ? result.text : "Decision not confirmed. Check the current attention list.";
      }
      $("inbox-feedback").textContent = notice.textContent;
      clearDraft();
      $("inbox-compose-toggle").focus();
      void load();
    } catch (error) {
      if (draft !== entry) return;
      if (operation === "message" && !error.code) {
        entry.uncertain = params;
        $("inbox-message").textContent = "Retry same message";
        receipt.textContent = "Delivery unconfirmed. Retry sends the exact same message, or cancel and check the inbox.";
      } else if (error.code === -32004 && operation !== "message") {
        receipt.textContent =
          'This session has running background work, so the reply cannot be recorded now. Try again when it is idle, or use "Send correlated message", which works while it runs.';
      } else receipt.textContent = error.code === -32004 ? "The session is busy. Wait for it to become idle, then refresh." :
        "Write not confirmed. Check the current list before trying again.";
    } finally {
      entry.sending = false;
      controls();
    }
  }

  panel.ontoggle = () => { if (panel.open && projects.options.length === 1) void loadProjects(); };
  $("inbox-project-more").onclick = () => void loadProjects();
  $("inbox-refresh").onclick = () => { if (!projects.value) void loadProjects(); else void load(); };
  $("inbox-more").onclick = () => void load(true);
  $("inbox-compose-toggle").onclick = () => compose();
  for (const select of [projects, filter]) select.onchange = () => {
    clearDraft(); $("inbox-feedback").textContent = ""; void load();
  };
  $("inbox-cancel").onclick = () => { clearDraft(); $("inbox-compose-toggle").focus(); };
  form.onsubmit = (event) => { event.preventDefault(); void submit("message"); };
  for (const operation of ["reply", "dismiss"]) $(`inbox-${operation}`).onclick = () => void submit(operation);
  return {
    attach(state) {
      connection = state;
      panel.hidden = !has(state, "state_projects", "state_read_v1");
      projects.replaceChildren(new Option("Choose project", ""));
      projectLoading = false;
      projectCursor = undefined;
      clearDraft();
      $("inbox-feedback").textContent = "";
      void load();
      if (panel.open && !panel.hidden) void loadProjects();
    },
    access(next) {
      // A transient lock or disconnect may disable writes, but never retarget a draft.
      if (next && draft && draft.sender !== next.link) clearDraft();
      owner = next;
      controls();
    },
  };
}

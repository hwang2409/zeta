import {$, phoneMedia} from "./transcript.js";

export const inboxFeatures = ["state_read_v1", "state_attention_detail_v1", "project_writes_v1", "inbox_reply_to_v1"];
const text = (tag, value) => Object.assign(document.createElement(tag), {textContent: value});
const hexId = (value) => typeof value === "string" && /^[a-f0-9]{32}$/.test(value);
const has = (link, method, feature) => link?.requests.includes(method) && (!feature || link.features.includes(feature));
const dateFormat = new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeStyle: "short"});
const utf8Encoder = new TextEncoder();
const isCut = (value) => typeof value === "string" && utf8Encoder.encode(value).length >= 65533;
const cutNote = (label) => {
  const note = text("p", `${label} cut at 64 KiB. Open it in the zeta TUI to read the rest.`);
  note.className = "help question-truncated";
  return note;
};
const appendStamp = (meta, hasParts, stamp) => {
  if (!stamp) return;
  if (hasParts) {
    const group = document.createElement("span");
    group.className = "meta-age";
    group.append("· ", stamp);
    meta.append(group);
  } else {
    meta.append(stamp);
  }
};
const kindLabels = {
  answer: "FYI", decision: "Decision", deferred: "Deferred", decided: "Decided",
  info: "Info", question: "Question", bug_report: "Bug report", change_request: "Change request", reply: "Reply",
};
const kindLabel = (kind) => kindLabels[kind] ?? String(kind ?? "");
const isQuestionKind = (row) => row?.requires_action === true || row?.kind === "decision" || row?.kind === "deferred";
const detailLabel = (row) => isQuestionKind(row) ? "Question" : "Details";
const nsToDate = (ns) => {
  if (typeof ns !== "number" || !Number.isFinite(ns) || ns <= 0) return null;
  const date = new Date(ns / 1e6);
  return Number.isFinite(date.valueOf()) ? date : null;
};
const relativeAge = (date) => {
  const sec = Math.max(0, Math.floor((Date.now() - date.valueOf()) / 1000));
  if (sec < 60) return "just now";
  if (sec < 3600) return `${Math.floor(sec / 60)}m ago`;
  if (sec < 86400) return `${Math.floor(sec / 3600)}h ago`;
  return `${Math.floor(sec / 86400)}d ago`;
};
const timeNode = (ns, {full = false} = {}) => {
  const date = nsToDate(ns);
  if (!date) return null;
  const node = text("time", full ? dateFormat.format(date) : relativeAge(date));
  node.dateTime = date.toISOString();
  node.title = dateFormat.format(date);
  return node;
};

export function inboxView(onPanelChange = null) {
  const panel = $("project-inbox");
  const layout = document.querySelector(".layout");
  const openBtn = $("open-inbox");
  const closeBtn = $("close-inbox");
  const projects = $("inbox-project");
  const filter = $("inbox-filter");
  const rows = $("inbox-rows");
  const notice = $("inbox-status");
  const more = $("inbox-more");
  const form = $("inbox-compose");
  const body = $("inbox-body");
  const detail = $("inbox-detail");
  const question = $("inbox-question");
  const methods = {message: "project_inbox_send", reply: "slash_run", dismiss: "slash_run"};
  const projectNames = new Map();
  const sessionNames = new Map();
  const sessionProjectsLoaded = new Set();
  let connection, owner, draft, detailRow, detailTrigger, cursor, projectCursor;
  let pagesLoaded = 1;
  let listEpoch = 0;
  let projectLoading = false;
  let sessionProject = "";
  let lastUsedProject = "";
  let canAutoSelect = false;
  let expectedOpen = panel.open;

  function senderLabel(sender) {
    if (typeof sender !== "string" || !sender) return "";
    if (projectNames.has(sender)) return projectNames.get(sender);
    if (/^p_[a-f0-9]+$/i.test(sender)) return "Another project";
    return sender;
  }

  function sessionLabel(sessionId) {
    if (typeof sessionId !== "string" || !sessionId) return "";
    const cached = sessionNames.get(sessionId);
    if (cached && !hexId(cached)) return cached;
    for (const button of document.querySelectorAll("#rows .session-select")) {
      if (button.dataset.session === sessionId && button.textContent.trim()) {
        const name = button.textContent.trim();
        if (!hexId(name)) {
          sessionNames.set(sessionId, name);
          return name;
        }
      }
    }
    return "";
  }

  function ownerLabel(currentOwner) {
    if (!currentOwner) return "";
    const direct = typeof currentOwner.name === "string" ? currentOwner.name.trim() : "";
    if (direct && !hexId(direct)) return direct;
    const fromCatalog = sessionLabel(currentOwner.id);
    if (fromCatalog && !hexId(fromCatalog)) return fromCatalog;
    return "this session";
  }

  const isReadOnly = () => Boolean(connection && has(connection, "state_projects", "state_read_v1") &&
    !connection.requests.includes("state_inbox_detail"));

  function resetFeedbackPosition() {
    const fb = $("inbox-feedback");
    if (fb && fb.parentElement !== panel) notice.after(fb);
  }

  function clearFeedback() {
    resetFeedbackPosition();
    $("inbox-feedback").textContent = "";
  }

  function hideDetail() {
    detail.hidden = true;
    detail.replaceChildren();
    detailRow = undefined;
    detailTrigger = undefined;
    if (detail.parentElement !== panel) rows.before(detail);
  }

  function availability(operation, row) {
    if (!owner) return "Open a session as owner to write. Observers and live participants can only read here.";
    if (operation === "message") {
      if (!owner.project) return "Open a session assigned to a project to send project messages.";
      if (!has(owner.link, methods.message, "project_writes_v1")) return "Serve did not negotiate project inbox writes.";
      if (row && !owner.link.features.includes("inbox_reply_to_v1")) return "Serve did not negotiate reply correlation.";
      return "";
    }
    if (!row) return "No attention item selected.";
    if (!has(owner.link, "slash_run")) return "This server cannot record replies or dismissals here.";
    if (owner.project !== row.project_id && row.requires_action !== true) return "Open an owner session in this project to act on this FYI.";
    if (!owner.idle) return "Wait for this session to become idle to reply or dismiss, or use Send correlated message.";
    if (owner.backgroundWork > 0) return "Background work is running; you can reply when it ends, or use Send correlated message.";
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
    $("inbox-write-sender").textContent = owner ? `Sending as ${ownerLabel(owner)}` : "Open a session you control to reply or send.";
  }

  function clearDraft() {
    draft = undefined;
    form.hidden = true;
    $("inbox-compose-meta").hidden = true;
    $("inbox-compose-meta").replaceChildren();
    question.hidden = true;
    question.replaceChildren();
    if (form.parentElement !== panel) rows.before(form);
    for (const id of ["inbox-kind", "inbox-title", "inbox-body"]) $(id).disabled = false;
    $("inbox-write-status").textContent = "";
    $("inbox-write-help").textContent = "";
  }

  function renderAttentionNodes(response, row) {
    const label = detailLabel(row);
    const nodes = [];
    let noted = false;
    if (typeof response.why === "string" && response.why.length) {
      const whyLabel = text("p", label);
      whyLabel.className = "entry-label";
      const whyBody = text("pre", response.why);
      whyBody.className = "question-why";
      nodes.push(whyLabel, whyBody);
      if (response.truncated === true && isCut(response.why)) {
        nodes.push(cutNote(label));
        noted = true;
      }
    }
    if (Array.isArray(response.options) && response.options.length) {
      const optLabel = text("p", "Options");
      optLabel.className = "entry-label";
      const list = document.createElement("ol");
      list.className = "question-options";
      for (const option of response.options) {
        const textValue = String(option);
        const li = text("li", textValue);
        if (response.truncated === true && isCut(textValue)) {
          li.append(cutNote("Option"));
          noted = true;
        }
        list.append(li);
      }
      nodes.push(optLabel, list);
    }
    if (typeof response.recommendation === "string" && response.recommendation.length) {
      const recLabel = text("p", "Recommendation");
      recLabel.className = "entry-label";
      const recBody = text("p", response.recommendation);
      recBody.className = "question-recommendation";
      nodes.push(recLabel, recBody);
      if (response.truncated === true && isCut(response.recommendation)) {
        nodes.push(cutNote("Recommendation"));
        noted = true;
      }
    }
    if (typeof response.decision === "string" && response.decision.length) {
      const replyLabel = text("p", "Reply");
      replyLabel.className = "entry-label";
      const replyBody = text("pre", response.decision);
      replyBody.className = "question-reply";
      nodes.push(replyLabel, replyBody);
      if (response.truncated === true && isCut(response.decision)) {
        nodes.push(cutNote("Reply"));
        noted = true;
      }
    } else if (row.resolved_by?.message_id) {
      const closedNote = text("p", "Closed by message.");
      closedNote.className = "help";
      nodes.push(closedNote);
    }
    if (response.truncated === true && !noted) {
      nodes.push(cutNote(label));
    }
    if (!nodes.length) {
      nodes.push(text("p", isQuestionKind(row) ? "No question details stored." : "No details stored."));
    }
    return nodes;
  }

  async function loadQuestion(entry) {
    const link = connection;
    const row = entry.row;
    const project = entry.project;
    question.hidden = false;
    if (!link?.features.includes("state_attention_detail_v1")) {
      question.replaceChildren(text("p", "This server cannot show the question; open it in the zeta TUI."));
      return;
    }
    if (!link.requests.includes("state_attention_detail")) {
      question.replaceChildren(text("p", "Question details require controller access."));
      return;
    }
    question.replaceChildren(text("p", isQuestionKind(row) ? "Loading question…" : "Loading details…"));
    try {
      const response = await link.rpc.call("state_attention_detail", {project_id: project, attention_id: row.attention_id});
      if (connection !== link || draft !== entry || project !== projects.value) return;
      if (response?.attention?.attention_id !== row.attention_id || response.attention.project_id !== project) throw new Error();
      question.replaceChildren(...renderAttentionNodes(response, row));
    } catch {
      if (connection === link && draft === entry) {
        question.replaceChildren(text("p", "Question details unavailable. Refresh the inbox and try again."));
      }
    }
  }

  function compose(row, trigger, entry) {
    let position;
    if (entry) {
      const items = [...rows.children];
      const index = items.indexOf(entry);
      position = {
        index,
        prevId: items[index - 1]?.dataset.itemId,
        nextId: items[index + 1]?.dataset.itemId,
      };
    }
    const nextDraft = {project: projects.value, row, sender: owner?.link, sending: false, trigger, position};
    draft = nextDraft;
    form.reset();
    for (const id of ["inbox-kind", "inbox-title", "inbox-body"]) $(id).disabled = false;
    clearFeedback();
    $("inbox-message-fields").hidden = Boolean(row);
    $("inbox-title").required = !row;
    $("inbox-kind").value = row ? "reply" : "info";
    $("inbox-title").value = row ? (row.title?.trim() ? `Re: ${row.title}` : "Re: attention item") : "";
    $("inbox-compose-title").textContent = row ? (row.title || "Attention item") : "Send project message";
    const composeMeta = $("inbox-compose-meta");
    composeMeta.replaceChildren();
    if (row) {
      const parts = [kindLabel(row.kind), row.status, sessionLabel(row.session_id)].filter(Boolean);
      if (parts.length) composeMeta.append(parts.join(" · "));
      appendStamp(composeMeta, parts.length > 0, timeNode(row.created_ns, {full: true}));
      composeMeta.hidden = false;
    } else {
      composeMeta.hidden = true;
    }
    $("inbox-message").textContent = row ? "Send correlated message" : "Send message";
    $("inbox-write-status").textContent = "";
    const correlation = $("inbox-correlation");
    correlation.hidden = !row;
    if (row) {
      correlation.textContent = row.requires_action === true ?
        "Reply and close records your decision and closes this item (needs an idle session with no running background work). Send correlated message sends a project message and closes this item when delivered, even while busy." :
        "Reply and close records your reply and closes this FYI (needs an idle session with no running background work). Send correlated message closes this FYI when delivered and works while busy. Dismiss closes it without a reply.";
      void loadQuestion(nextDraft);
    } else {
      question.hidden = true;
      question.replaceChildren();
    }
    if (entry) entry.append(form);
    else if (form.parentElement !== panel) rows.before(form);
    form.hidden = false;
    controls();
    (row ? body : $("inbox-title")).focus();
  }

  async function readBody(row, button, entry) {
    const link = connection;
    const project = projects.value;
    if (row.project_id !== project) return;
    detailRow = row;
    detailTrigger = button;
    entry.append(detail);
    detail.hidden = false;
    detail.tabIndex = -1;
    if (!has(link, "state_inbox_detail", "state_read_v1")) {
      detail.replaceChildren(text("p", "Message bodies require controller access."));
      detail.focus();
      return;
    }
    detail.replaceChildren(text("p", "Loading message…"));
    detail.focus();
    try {
      const response = await link.rpc.call("state_inbox_detail", {project_id: project, message_id: row.message_id});
      if (connection !== link || project !== projects.value || detailRow !== row) return;
      if (response?.message?.message_id !== row.message_id || response.message.project_id !== project) throw new Error();
      const msg = response.message;
      const heading = text("h4", msg.summary || row.summary);
      heading.tabIndex = -1;
      const meta = document.createElement("p");
      meta.className = "meta";
      const metaParts = [kindLabel(msg.kind ?? row.kind), senderLabel(msg.sender ?? row.sender)].filter(Boolean);
      if (metaParts.length) meta.append(metaParts.join(" · "));
      const stamp = timeNode(msg.created_ns ?? row.created_ns, {full: true});
      appendStamp(meta, metaParts.length > 0, stamp);
      const close = text("button", "Close message");
      close.type = "button";
      close.onclick = () => { hideDetail(); button.focus(); };
      const children = [heading, meta, text("pre", response.body)];
      if (response.truncated) {
        const cut = text("p", "Message cut at 64 KiB. Open it in the zeta TUI to read the rest.");
        cut.className = "help";
        children.push(cut);
      }
      children.push(close);
      detail.replaceChildren(...children);
      heading.focus();
    } catch {
      if (connection === link && detailRow === row) {
        detail.replaceChildren(text("p", "Message body unavailable. Refresh the inbox and try again."));
        detail.focus();
      }
    }
  }

  async function readAttention(row, button, entry) {
    const link = connection;
    const project = projects.value;
    if (row.project_id !== project) return;
    detailRow = row;
    detailTrigger = button;
    entry.append(detail);
    detail.hidden = false;
    detail.tabIndex = -1;
    if (!link?.features.includes("state_attention_detail_v1")) {
      detail.replaceChildren(text("p", "This server cannot show item details; open it in the zeta TUI."));
      detail.focus();
      return;
    }
    if (!link.requests.includes("state_attention_detail")) {
      detail.replaceChildren(text("p", "Item details require controller access."));
      detail.focus();
      return;
    }
    detail.replaceChildren(text("p", "Loading details…"));
    detail.focus();
    try {
      const response = await link.rpc.call("state_attention_detail", {project_id: project, attention_id: row.attention_id});
      if (connection !== link || project !== projects.value || detailRow !== row) return;
      if (response?.attention?.attention_id !== row.attention_id || response.attention.project_id !== project) throw new Error();
      const att = response.attention;
      const heading = text("h4", att.title || row.title);
      heading.tabIndex = -1;
      const meta = document.createElement("p");
      meta.className = "meta";
      const metaParts = [kindLabel(att.kind ?? row.kind), att.status ?? row.status, sessionLabel(att.session_id ?? row.session_id)].filter(Boolean);
      if (metaParts.length) meta.append(metaParts.join(" · "));
      appendStamp(meta, metaParts.length > 0, timeNode(att.created_ns ?? row.created_ns, {full: true}));
      const close = text("button", "Close");
      close.type = "button";
      close.onclick = () => { hideDetail(); button.focus(); };
      detail.replaceChildren(heading, meta, ...renderAttentionNodes(response, att), close);
      heading.focus();
    } catch {
      if (connection === link && detailRow === row) {
        detail.replaceChildren(text("p", "Item details unavailable. Refresh the inbox and try again."));
        detail.focus();
      }
    }
  }

  function item(row, mode) {
    const entry = document.createElement("li");
    const isInbox = mode === "inbox";
    const id = isInbox ? row.message_id : row.attention_id;
    if (id) entry.dataset.itemId = id;
    const title = isInbox ? row.summary : row.title;
    const meta = document.createElement("p");
    meta.className = "meta";
    const parts = [
      kindLabel(row.kind),
      row.status,
      isInbox ? senderLabel(row.sender) : sessionLabel(row.session_id),
    ].filter(Boolean);
    if (parts.length) meta.append(parts.join(" · "));
    appendStamp(meta, parts.length > 0, timeNode(row.created_ns));
    entry.append(text("strong", title), meta);
    if (row.resolved_by?.message_id) entry.append(text("p", "Closed by message"));
    if ((isInbox && hexId(row.message_id)) || (!isInbox && hexId(row.attention_id))) {
      const label = isInbox ? "Read message" :
        (row.status !== "open" || isReadOnly()) ? "View" : "Review actions";
      const button = text("button", label);
      button.type = "button";
      button.setAttribute("aria-label", `${label}: ${title}`);
      button.onclick = () => isInbox ? void readBody(row, button, entry) :
        row.status !== "open" ? void readAttention(row, button, entry) :
        compose(row, button, entry);
      entry.append(button);
    }
    return entry;
  }

  async function ensureSessionNames(link, project) {
    if (sessionProjectsLoaded.has(project) || !has(link, "state_sessions", "state_read_v1")) return;
    try {
      const page = await link.rpc.call("state_sessions", {project_id: project, limit: 200});
      if (connection !== link) return;
      for (const row of page?.items ?? []) {
        if (typeof row?.session_id === "string" && typeof row?.title === "string" && row.title.trim()) {
          sessionNames.set(row.session_id, row.title.trim());
        }
      }
      sessionProjectsLoaded.add(project);
    } catch { /* Fall back to DOM catalog names or omit session name. */ }
  }

  async function load({append = false, pages = 1, focusRow = null} = {}) {
    const link = connection;
    const project = projects.value;
    const mode = filter.value;
    const epoch = ++listEpoch;
    if (!append && !focusRow) {
      hideDetail();
      if (rows.contains(form)) clearDraft();
      resetFeedbackPosition();
      rows.replaceChildren();
      cursor = undefined;
      pagesLoaded = 1;
    }
    more.hidden = true;
    controls();
    if (!panel.open || !project) { notice.textContent = "Choose a project."; return; }
    const method = mode === "inbox" ? "state_inbox" : "state_attention";
    if (!has(link, method, "state_read_v1")) { notice.textContent = "This view is unavailable on this connection."; return; }
    const params = {project_id: project, limit: 20};
    if (mode !== "inbox") Object.assign(params, mode === "done" ? {status: "done"} : {list: mode});
    notice.textContent = "Loading…";
    try {
      if (mode !== "inbox") {
        await ensureSessionNames(link, project);
        if (connection !== link || epoch !== listEpoch) return;
      }
      if (append) {
        const page = await link.rpc.call(method, {...params, cursor});
        if (connection !== link || epoch !== listEpoch) return;
        rows.append(...page.items.filter((row) => row.project_id === project).map((row) => item(row, mode)));
        cursor = page.next_cursor;
        pagesLoaded++;
      } else {
        const targetPages = Math.max(1, pages);
        const collected = [];
        let nextCursor;
        let fetchedPages = 0;
        for (let i = 0; i < targetPages; i++) {
          const page = await link.rpc.call(method, {...params, ...(nextCursor ? {cursor: nextCursor} : {})});
          if (connection !== link || epoch !== listEpoch) return;
          for (const row of page.items) {
            if (row.project_id === project) collected.push(item(row, mode));
          }
          fetchedPages++;
          nextCursor = page.next_cursor;
          if (!nextCursor) break;
        }
        hideDetail();
        if (rows.contains(form)) clearDraft();
        resetFeedbackPosition();
        rows.replaceChildren(...collected);
        cursor = nextCursor;
        pagesLoaded = fetchedPages;
      }
      more.hidden = !cursor;
      notice.textContent = rows.children.length ? `${rows.children.length} shown${cursor ? " · more available" : ""}` : "No items in this view.";
      if (focusRow) {
        const items = [...rows.children];
        const nextTarget = focusRow.nextId && items.find((el) => el.dataset.itemId === focusRow.nextId);
        const prevTarget = !nextTarget && focusRow.prevId && items.find((el) => el.dataset.itemId === focusRow.prevId);
        const target = nextTarget || prevTarget || items[Math.min(Math.max(0, focusRow.index ?? 0), items.length - 1)];
        const fb = $("inbox-feedback");
        if (target && fb.textContent) {
          if (prevTarget) target.append(fb);
          else target.prepend(fb);
        }
        const targetButton = target?.querySelector("button");
        if (targetButton) {
          targetButton.focus();
          targetButton.scrollIntoView({block: "nearest"});
        } else {
          $("inbox-compose-toggle").focus();
        }
        if (fb.textContent) fb.scrollIntoView({block: "nearest"});
      }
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
      for (const row of page.items) {
        projectNames.set(row.project_id, row.name);
        projects.add(new Option(row.name, row.project_id));
      }
      projectCursor = page.next_cursor;
      button.hidden = !projectCursor;
      if (projects.options.length === 1) notice.textContent = "No projects available.";
      else if (panel.open) maybePreselectProject();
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
    const cleanOutput = (value) => (row?.attention_id && typeof value === "string") ?
      value.replaceAll(row.attention_id, row.title?.trim() || "this item") : value;
    const receipt = $("inbox-write-status");
    const button = $(`inbox-${operation}`);
    let refused = false;
    entry.sending = true;
    controls();
    receipt.textContent = "Submitting…";
    try {
      const result = await sender.link.rpc.call(methods[operation], params);
      if (draft !== entry) return;
      let feedback;
      if (operation === "message") {
        if (!hexId(result?.data?.message_id) || typeof result.data.pending !== "boolean") throw new Error();
        const title = (params.mutation?.title ?? "").trim();
        feedback = result.data.pending ? "Message saved for later delivery. Do not resend." :
          (title ? `Message sent · ${title}` : "Message sent.");
      } else if (operation === "reply") {
        if (result?.kind !== "output" || result.text !== "replied to 1 attention item(s)") {
          refused = true;
          receipt.textContent = (result?.kind === "output" && cleanOutput(result.text)) || "Decision not confirmed. Check the current attention list.";
          return;
        }
        feedback = row.title?.trim() ? `Replied to ${row.title}` : "Reply recorded.";
      } else {
        if (result?.kind !== "output" || result.text !== `dismissed ${row.attention_id}`) {
          refused = true;
          receipt.textContent = (result?.kind === "output" && cleanOutput(result.text)) || "Decision not confirmed. Check the current attention list.";
          return;
        }
        feedback = row.title?.trim() ? `Dismissed ${row.title}` : "Item dismissed.";
      }
      const focusRow = entry.position ?? null;
      const keepPages = pagesLoaded;
      notice.textContent = feedback;
      resetFeedbackPosition();
      $("inbox-feedback").textContent = feedback;
      clearDraft();
      if (!focusRow) {
        $("inbox-compose-toggle").focus();
        $("inbox-feedback").scrollIntoView({block: "nearest"});
      }
      void load({pages: keepPages, focusRow});
    } catch (error) {
      if (draft !== entry) return;
      refused = true;
      if (operation === "message" && !error.code) {
        entry.uncertain = params;
        $("inbox-message").textContent = "Retry same message";
        receipt.textContent = "Delivery unconfirmed. Retry sends the exact same message, or cancel and check the inbox.";
      } else if (error.code === -32004 && operation !== "message") {
        receipt.textContent =
          'This session has running background work, so the reply cannot be recorded now. Try again when it is idle, or use "Send correlated message", which works while it runs.';
        owner?.syncBackground?.(panel.open);
      } else receipt.textContent = error.code === -32004 ? "The session is busy. Wait for it to become idle, then refresh." :
        "Write not confirmed. Check the current list before trying again.";
    } finally {
      entry.sending = false;
      if (draft === entry && receipt.textContent === "Submitting…") receipt.textContent = "";
      controls();
      if (refused && draft === entry && (document.activeElement === document.body || form.contains(document.activeElement))) {
        if (button && !button.hidden && !button.disabled) button.focus();
        else { receipt.tabIndex = -1; receipt.focus(); }
      }
    }
  }

  function cancelDraft() {
    const trigger = draft?.trigger;
    clearDraft();
    (trigger?.isConnected ? trigger : $("inbox-compose-toggle")).focus();
  }

  function closePanel(focusTrigger = false, {fromHistory = false, closeDetails = false} = {}) {
    const wasPanel = layout?.dataset.panel === "inbox";
    const wasOpen = wasPanel || (closeDetails && panel.open);
    if (wasPanel) delete layout.dataset.panel;
    openBtn?.setAttribute("aria-expanded", "false");
    if ((wasPanel || closeDetails) && panel.open) {
      expectedOpen = false;
      panel.open = false;
      owner?.syncBackground?.(false);
    }
    if (!fromHistory && wasOpen) onPanelChange?.(null);
    if (focusTrigger && openBtn && openBtn.offsetParent !== null) {
      openBtn.focus();
    }
  }

  function maybePreselectProject() {
    const target = sessionProject || lastUsedProject;
    if (!target || projects.value === target) return false;
    if (projects.value && !canAutoSelect) return false;
    const exists = [...projects.options].some((option) => option.value === target);
    if (!exists) return false;
    projects.value = target;
    canAutoSelect = false;
    clearDraft();
    clearFeedback();
    void load();
    return true;
  }

  function openPanel({fromHistory = false} = {}) {
    if (!layout || panel.hidden) return;
    const isPhone = Boolean(window.matchMedia?.(phoneMedia)?.matches);
    const wasOpen = isPhone ? layout.dataset.panel === "inbox" : panel.open;
    if (isPhone) {
      layout.dataset.panel = "inbox";
      openBtn?.setAttribute("aria-expanded", "true");
    }
    if (!panel.open) {
      expectedOpen = true;
      panel.open = true;
    }
    if (projects.options.length === 1) void loadProjects();
    else maybePreselectProject();
    owner?.syncBackground?.(true);
    if (!fromHistory && !wasOpen) onPanelChange?.("inbox");
    if (isPhone) (closeBtn ?? $("inbox-panel-title") ?? projects)?.focus();
  }

  if (openBtn) {
    openBtn.onclick = () => {
      if (layout?.dataset.panel === "inbox") closePanel(true);
      else openPanel();
    };
  }
  if (closeBtn) closeBtn.onclick = () => closePanel(true);
  detail.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || event.defaultPrevented || event.isComposing || detail.hidden) return;
    event.preventDefault();
    const trigger = detailTrigger;
    hideDetail();
    if (trigger?.isConnected) trigger.focus();
  });
  panel.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || event.defaultPrevented || event.isComposing || layout?.dataset.panel !== "inbox") return;
    if (!form.hidden || !detail.hidden) return;
    event.preventDefault();
    closePanel(true);
  });
  if (window.matchMedia) {
    window.matchMedia(phoneMedia).addEventListener("change", (ev) => {
      if (!ev.matches && layout?.dataset.panel === "inbox") {
        delete layout.dataset.panel;
        openBtn?.setAttribute("aria-expanded", "false");
      }
    });
  }

  panel.ontoggle = () => {
    const userToggle = panel.open !== expectedOpen;
    expectedOpen = panel.open;
    if (panel.open) {
      if (projects.options.length === 1) void loadProjects();
      else maybePreselectProject();
    }
    owner?.syncBackground?.(panel.open);
    if (userToggle) onPanelChange?.(panel.open ? "inbox" : null);
  };
  $("inbox-project-more").onclick = () => void loadProjects();
  $("inbox-refresh").onclick = () => { if (!projects.value) void loadProjects(); else void load(); };
  $("inbox-more").onclick = () => void load({append: true});
  $("inbox-compose-toggle").onclick = () => compose();
  projects.onchange = () => {
    canAutoSelect = false;
    if (projects.value) lastUsedProject = projects.value;
    clearDraft(); clearFeedback(); void load();
  };
  filter.onchange = () => {
    clearDraft(); clearFeedback(); void load();
  };
  $("inbox-cancel").onclick = cancelDraft;
  form.onkeydown = (event) => {
    if (event.key === "Escape" && !event.isComposing && !draft?.sending) {
      event.preventDefault();
      cancelDraft();
    }
  };
  form.onsubmit = (event) => { event.preventDefault(); void submit("message"); };
  for (const operation of ["reply", "dismiss"]) $(`inbox-${operation}`).onclick = () => void submit(operation);
  return {
    attach(state) {
      connection = state;
      const hidden = !has(state, "state_projects", "state_read_v1");
      panel.hidden = hidden;
      if (openBtn) openBtn.hidden = hidden;
      if (hidden) closePanel(false);
      projects.replaceChildren(new Option("Choose project", ""));
      projectNames.clear();
      sessionNames.clear();
      sessionProjectsLoaded.clear();
      projectLoading = false;
      projectCursor = undefined;
      pagesLoaded = 1;
      canAutoSelect = Boolean(sessionProject || lastUsedProject);
      clearDraft();
      clearFeedback();
      void load();
      if (panel.open && !panel.hidden) void loadProjects();
    },
    access(next) {
      // A transient lock or disconnect may disable writes, but never retarget a draft.
      const prev = owner;
      if (next && draft && draft.sender !== next.link) clearDraft();
      owner = next;
      const wasBlocked = Boolean(prev && (!prev.idle || prev.backgroundWork > 0));
      const nowReady = Boolean(next && next.idle && !next.backgroundWork);
      if (draft && wasBlocked && nowReady && !draft.sending && !draft.uncertain) {
        $("inbox-write-status").textContent = "";
      }
      controls();
    },
    setProject(projectId) {
      const next = typeof projectId === "string" ? projectId : "";
      if (next !== sessionProject) {
        sessionProject = next;
        if (next) canAutoSelect = true;
        if (panel.open && projects.options.length > 1) maybePreselectProject();
      }
    },
    openPanel(opts) { openPanel(opts); },
    closePanel(focusTrigger = false, opts) { closePanel(focusTrigger, opts); },
  };
}

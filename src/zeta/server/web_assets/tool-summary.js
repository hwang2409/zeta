// One-line tool card argument summaries ported from src/zeta/tui/cards/tool.py,
// base.py, agent.py, and agent_message.py, plus shared plain tool card rendering.

const SUMMARY_LIMIT = 140;
const OSC_RE = /(?:\x1b\]|\x9d)[^\x07\x1b\x9c\x9d]*(?:\x07|\x1b\\|\x9c)/g;
const ESC_RE = /\x1b[PX^_][^\x1b\n]*\x1b\\/g;
const C1_DCS_RE = /\x90[^\x90\x9c\x1b]*(?:\x9c|\x1b\\)/g;
const CSI_RE = /(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]/g;
const UNSAFE_CTRL_RE = /[\x00-\x08\x0b-\x1f\x7f-\x9f]/g;

function stripControls(value) {
  if (typeof value !== "string" || !value) return "";
  return value
    .replace(OSC_RE, "")
    .replace(C1_DCS_RE, "")
    .replace(ESC_RE, "")
    .replace(CSI_RE, "")
    .replace(UNSAFE_CTRL_RE, "");
}

function oneLine(value, limit = SUMMARY_LIMIT) {
  const clean = stripControls(String(value ?? ""))
    .replace(/\r\n|\r|\n/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (!clean) return "";
  if (clean.length <= limit) return clean;
  return `${clean.slice(0, Math.max(0, limit - 1)).trimEnd()}…`;
}

function readableArgument(value, depth = 0) {
  if (value === null || value === undefined) return String(value);
  if (typeof value === "string") return value.replace(/\r\n|\r|\n/g, " ");
  if (typeof value !== "object") return String(value);
  if (depth >= 2) return Array.isArray(value) ? "[…]" : "{…}";
  if (Array.isArray(value)) {
    const items = [];
    for (let i = 0; i < value.length && i < 8; i++) items.push(readableArgument(value[i], depth + 1));
    if (value.length > 8) items.push("…");
    return `[${items.join(", ")}]`;
  }
  const keys = Object.keys(value).sort();
  const pairs = [];
  for (let i = 0; i < keys.length && i < 8; i++) {
    pairs.push(`${keys[i]}=${readableArgument(value[keys[i]], depth + 1)}`);
  }
  if (keys.length > 8) pairs.push("…");
  return `{${pairs.join(" ")}}`;
}

function callDetail(args, limit = SUMMARY_LIMIT) {
  if (typeof args === "string") return oneLine(args, limit);
  if (!args || typeof args !== "object" || Array.isArray(args)) return "";
  for (const key of ["command", "cmd"]) {
    if (key in args && args[key] !== undefined && args[key] !== null) {
      return oneLine(readableArgument(args[key]), limit);
    }
  }
  const keys = Object.keys(args).sort();
  if (!keys.length) return "";
  let joined = "";
  for (const key of keys) {
    const piece = `${key}=${readableArgument(args[key])}`;
    joined = joined ? `${joined} ${piece}` : piece;
    if (joined.length > limit + 32) break;
  }
  return oneLine(joined, limit);
}

function cardPath(args, structured) {
  if (typeof args?.path === "string" && args.path) return oneLine(args.path);
  if (Array.isArray(args?.files)) return `${args.files.length} files`;
  if (typeof structured?.path === "string" && structured.path) return oneLine(structured.path);
  return "";
}

function shortAgentHandle(handle) {
  if (typeof handle !== "string" || !handle) return "";
  const sep = handle.indexOf(":");
  return oneLine(sep >= 0 ? handle.slice(sep) : handle);
}

function codeSummary(args, structured) {
  const proj = structured?.code_mode?.version === 1 ? structured.code_mode : null;
  if (Array.isArray(proj?.calls)) {
    const omitted = Number.isInteger(proj.omitted_calls) ? proj.omitted_calls : 0;
    let label = `${proj.calls.length + omitted} calls`;
    if (Number.isInteger(proj.output_bytes)) label += ` · emitted ${proj.output_bytes} bytes`;
    return label;
  }
  if (typeof args?.script === "string") {
    const lines = args.script ? args.script.replace(/\r?\n$/, "").split(/\r?\n/).length : 0;
    return `${lines} lines`;
  }
  return "";
}

function todoSummary(structured) {
  const counts = structured?.counts;
  if (!counts || typeof counts !== "object") return "";
  const active = Number.isInteger(counts.in_progress) ? counts.in_progress : 0;
  const pending = Number.isInteger(counts.pending) ? counts.pending : 0;
  const complete = Number.isInteger(counts.completed) ? counts.completed : 0;
  return `${active} active · ${pending} pending · ${complete} done`;
}

function mcpDiscoverSummary(args, structured) {
  if (structured?.action === "search" && Array.isArray(structured.matches)) {
    const query = typeof structured.query === "string" ? structured.query :
      (typeof args?.query === "string" ? args.query : "");
    const parts = [query ? `search "${oneLine(query, 80)}"` : "search"];
    if (typeof structured.server === "string" && structured.server) {
      parts.push(`server=${oneLine(structured.server, 40)}`);
    }
    const count = structured.matches.length;
    parts.push(`${count} ${count === 1 ? "match" : "matches"}`);
    return oneLine(parts.join(" · "));
  }
  if (typeof args?.query === "string" && args.query) {
    return oneLine(`search "${args.query}"`);
  }
  return "";
}

export function summarizeToolCall(name, args, result = null, previous = "") {
  const toolName = typeof name === "string" ? name.trim().toLowerCase() : "";
  const structured = result?.structured_content && typeof result.structured_content === "object" ?
    result.structured_content : null;
  const hasArgs = args !== undefined;
  let computed = "";

  if (toolName === "bash" || toolName === "exec") {
    if (hasArgs) computed = callDetail(args);
  } else if (toolName === "read" || toolName === "write" || toolName === "edit") {
    computed = cardPath(args, structured) || (hasArgs ? callDetail(args) : "");
  } else if (toolName === "agent") {
    if (hasArgs && args && typeof args === "object" && !Array.isArray(args)) {
      const agentType = (typeof args.agent_type === "string" && args.agent_type) ||
        (typeof args.preset === "string" && args.preset) || "";
      const description = typeof args.description === "string" && args.description ? args.description : "";
      const model = typeof args.model === "string" && args.model ? args.model : "";
      const parts = [agentType, description, model].filter(Boolean);
      computed = parts.length ? oneLine(parts.join(" · ")) : callDetail(args);
    } else if (hasArgs) {
      computed = callDetail(args);
    }
  } else if (toolName === "agent_send") {
    const handle = shortAgentHandle(args?.child_instance_id);
    if (handle) computed = oneLine(`→ ${handle}`);
    else if (hasArgs) computed = callDetail(args);
  } else if (toolName === "ask_parent") {
    if (typeof args?.question === "string" && args.question) {
      const kind = typeof args.kind === "string" && args.kind && args.kind !== "question" ? args.kind : "";
      computed = oneLine(kind ? `${kind}: ${args.question}` : args.question);
    } else if (hasArgs) {
      computed = callDetail(args);
    }
  } else if (toolName === "agent_status") {
    if (Array.isArray(structured?.children)) {
      const n = structured.children.length;
      computed = `${n} ${n === 1 ? "child" : "children"}`;
    } else {
      computed = shortAgentHandle(structured?.handle ?? args?.handle) || (hasArgs ? callDetail(args) : "");
    }
  } else if (toolName === "agent_output" || toolName === "agent_cancel") {
    computed = shortAgentHandle(structured?.handle ?? args?.handle) || (hasArgs ? callDetail(args) : "");
  } else if (toolName === "code") {
    computed = codeSummary(args, structured) || (hasArgs ? callDetail(args) : "");
  } else if (toolName === "todo") {
    computed = todoSummary(structured) || (hasArgs ? callDetail(args) : "");
  } else if (toolName === "skill") {
    computed = (typeof args?.name === "string" && args.name) ? oneLine(args.name) : (hasArgs ? callDetail(args) : "");
  } else if (toolName === "mcp_discover") {
    computed = mcpDiscoverSummary(args, structured) || (hasArgs ? callDetail(args) : "");
  } else if (toolName === "finish") {
    const status = (typeof structured?.status === "string" && structured.status) ||
      (typeof args?.status === "string" && args.status) || "";
    const summary = (typeof structured?.summary === "string" && structured.summary) ||
      (typeof args?.summary === "string" && args.summary) || "";
    const parts = [status, summary].filter(Boolean);
    computed = parts.length ? oneLine(parts.join(" · ")) : (hasArgs ? callDetail(args) : "");
  } else if (hasArgs) {
    computed = callDetail(args);
  }

  return computed || previous || "";
}

function el(tag, className, text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text;
  return node;
}

export function renderToolSummary(summary, row) {
  let nameEl = summary.firstElementChild;
  let argEl = summary.querySelector(":scope > code.tool-summary");
  let stateEl = summary.lastElementChild;
  if (!nameEl || nameEl.tagName !== "STRONG" || !stateEl || stateEl.tagName !== "SPAN") {
    nameEl = el("strong");
    argEl = el("code", "tool-summary");
    stateEl = el("span");
    summary.replaceChildren(nameEl, argEl, stateEl);
  } else if (!argEl) {
    argEl = el("code", "tool-summary");
    summary.insertBefore(argEl, stateEl);
  }
  nameEl.textContent = row.name;
  const text = row.summary || "";
  argEl.textContent = text;
  argEl.hidden = !text;
  if (text) argEl.title = text;
  else argEl.removeAttribute("title");
  stateEl.textContent = row.state;
  // One spoken name for the card: "bash, ls -la, Done" rather than "bashDone".
  summary.setAttribute("aria-label", [row.name, text, row.state].filter(Boolean).join(", "));
}

export function renderToolArgs(argsBox, row, {hasEarlier = false, canLoadEarlier = false, onLoadEarlier = null} = {}) {
  const missingOnEarlier = row.args === undefined && !row.argsUnavailable && hasEarlier &&
    typeof onLoadEarlier === "function";
  if (missingOnEarlier) {
    if (argsBox.dataset.mode !== "earlier") {
      const note = el("p", "tool-earlier-note");
      note.append(document.createTextNode("Arguments are on an earlier page. "));
      const btn = el("button", "tool-earlier-link", "Load earlier messages");
      btn.type = "button";
      note.append(btn);
      argsBox.replaceChildren(note);
      argsBox.dataset.mode = "earlier";
    }
    const btn = argsBox.querySelector("button.tool-earlier-link");
    if (btn) {
      btn.disabled = !canLoadEarlier;
      btn.onclick = () => { if (!btn.disabled) onLoadEarlier(); };
    }
    return;
  }
  let pre = argsBox.dataset.mode === "plain" ? argsBox.firstElementChild : null;
  if (!pre || pre.tagName !== "PRE") {
    pre = el("pre", "tool-output");
    argsBox.replaceChildren(pre);
    argsBox.dataset.mode = "plain";
  }
  pre.textContent = row.args || "Not available";
}

export function renderPlainToolCard(details, row, opts = {}) {
  if (details.dataset.mode !== "plain") {
    const summary = el("summary");
    const body = el("div", "tool-body");
    const argsBox = el("div", "tool-args-slot");
    body.append(
      el("p", "entry-label", "Arguments"), argsBox,
      el("p", "entry-label", "Output"), el("pre", "tool-output"),
    );
    details.replaceChildren(summary, body);
    details.dataset.mode = "plain";
  }
  const [summary, body] = details.children;
  renderToolSummary(summary, row);
  renderToolArgs(body.children[1], row, opts);
  body.children[2].textContent = /\[truncated: \d+ bytes\]/.test(row.text || "") ? "Output (truncated)" : "Output";
  body.children[3].textContent = row.text || "No output";
}

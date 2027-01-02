import {$, cwdBasename, sessionTitle} from "./transcript.js";

// The sessions home: every session of the home (or of serve's launch project), grouped by project,
// groups by latest activity, rows recent first. Search runs on the server (`state_sessions {query}`).
export const sessionsFeatures = ["state_read_v1", "state_sessions_query_v1", "home_read_scope_v1", "session_in_scope"];

const pageSize = 50;
const searchDelayMs = 250;
const maxProjectPages = 5;
const fullDate = new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeStyle: "short"});
const shortDate = new Intl.DateTimeFormat(undefined, {month: "short", day: "numeric"});
const relative = new Intl.RelativeTimeFormat(undefined, {numeric: "auto", style: "short"});

function node(tag, text = "", className = "") {
  const element = document.createElement(tag);
  if (text) element.textContent = text;
  if (className) element.className = className;
  return element;
}

const nsToMs = (ns) => (Number.isFinite(ns) ? Math.floor(ns / 1e6) : null);

// A state row in the shape the rest of the client reads (`sessionTitle`, notices, the inbox).
function catalogRow(item) {
  const created = nsToMs(item.created_ns);
  const updated = nsToMs(item.updated_ns);
  return {
    session_id: item.session_id,
    project_id: typeof item.project_id === "string" ? item.project_id : null,
    name: typeof item.title === "string" ? item.title : "",
    first_message_preview: typeof item.preview === "string" ? item.preview : "",
    cwd: typeof item.cwd === "string" ? item.cwd : "",
    model: item.model ?? null,
    created_at: created === null ? null : new Date(created).toISOString(),
    updated_at: updated === null ? null : new Date(updated).toISOString(),
    updated_ms: updated,
    status: item.status,
    attention_open: Number.isSafeInteger(item.attention_open) ? item.attention_open : 0,
    in_scope: item.in_scope,
  };
}

export function relativeTime(ms, now = Date.now()) {
  if (!Number.isFinite(ms)) return "";
  const seconds = Math.round((ms - now) / 1000);
  const abs = Math.abs(seconds);
  if (abs < 60) return "just now";
  if (abs < 3600) return relative.format(Math.round(seconds / 60), "minute");
  if (abs < 86400) return relative.format(Math.round(seconds / 3600), "hour");
  if (abs < 7 * 86400) return relative.format(Math.round(seconds / 86400), "day");
  return shortDate.format(new Date(ms));
}

function statusOf(row) {
  if (row.status === "approval" || row.attention_open > 0) return ["waiting", "Waiting for you"];
  if (row.status === "running") return ["running", "Running"];
  if (row.status === "unknown") return ["elsewhere", "Open elsewhere"];
  if (row.status === "failed") return ["failed", "Failed"];
  return ["idle", ""];
}

export function sessionsList({onOpen, onRows, emptyHint}) {
  const groupsRoot = $("session-groups");
  const status = $("list-status");
  const search = $("session-search");
  const more = $("more-sessions");
  const retry = $("list-retry");
  const scopeNote = $("scope-note");
  const projectNames = new Map();
  let state = null;
  let rows = [];
  // Every id the last full read returned, including rows hidden as outside the launch scope.
  let seenIds = new Set();
  let next = null;
  let pages = 1;
  let query = "";
  let seq = 0;
  let loading = false;
  let currentId = null;
  let searchTimer;

  function setBusy(busy) {
    loading = busy;
    $("refresh").setAttribute("aria-disabled", String(!state || busy));
    more.setAttribute("aria-disabled", String(busy));
    if (busy && groupsRoot.childElementCount) groupsRoot.setAttribute("aria-busy", "true");
    else groupsRoot.removeAttribute("aria-busy");
  }

  function hideRetry() {
    if (document.activeElement === retry) $("refresh").focus();
    retry.hidden = true;
  }

  function hideMore() {
    if (document.activeElement === more) ([...groupsRoot.querySelectorAll(".session-select")].at(-1) ?? $("catalog-title")).focus();
    more.hidden = true;
  }

  function sessionRow(row) {
    const item = node("li", "", "session");
    item.dataset.session = row.session_id;
    const [kind, label] = statusOf(row);
    item.dataset.status = kind;
    const button = node("button", "", "session-select");
    button.type = "button";
    button.dataset.session = row.session_id;
    button.setAttribute("aria-current", String(row.session_id === currentId));
    // The row's name is its title; status, preview, and time describe it.
    const top = node("span", "", "row-top");
    const name = node("span", sessionTitle(row), "session-name");
    name.id = `row-${row.session_id}-name`;
    top.append(name);
    const described = [];
    if (label) {
      const tag = node("span", label, `tag status ${kind}`);
      tag.id = `row-${row.session_id}-status`;
      described.push(tag.id);
      top.append(tag);
    }
    button.append(top);
    button.setAttribute("aria-labelledby", name.id);
    const preview = row.first_message_preview.replace(/\s+/g, " ").trim();
    if (row.name.trim() && preview) {
      const text = node("span", preview, "preview");
      text.id = `row-${row.session_id}-preview`;
      described.push(text.id);
      button.append(text);
    }
    const meta = node("span", "", "meta");
    meta.id = `row-${row.session_id}-meta`;
    described.push(meta.id);
    if (Number.isFinite(row.updated_ms)) {
      const time = node("time", relativeTime(row.updated_ms));
      time.dateTime = new Date(row.updated_ms).toISOString();
      time.title = fullDate.format(new Date(row.updated_ms));
      meta.append(time);
    }
    if (row.model) meta.append(node("span", row.model));
    meta.append(node("code", row.session_id.slice(0, 8), "session-id"));
    button.append(meta);
    button.setAttribute("aria-describedby", described.join(" "));
    button.onclick = () => onOpen(row);
    item.append(button);
    return item;
  }

  function groupKey(row) {
    if (row.project_id) return `p:${row.project_id}`;
    return `f:${row.cwd}`;
  }

  function groupLabel(row) {
    const name = row.project_id ? projectNames.get(row.project_id) : "";
    return name || cwdBasename(row.cwd) || "No folder";
  }

  function render() {
    const focusedId = groupsRoot.contains(document.activeElement) ? document.activeElement.dataset.session : null;
    const groups = new Map();
    for (const row of rows) {
      const key = groupKey(row);
      if (!groups.has(key)) groups.set(key, {label: groupLabel(row), cwd: row.cwd, rows: []});
      groups.get(key).rows.push(row);
    }
    const sections = [...groups.values()].map((group) => {
      const section = node("section", "", "session-group");
      const heading = node("h2", "", "group-title");
      heading.append(node("span", group.label, "group-name"));
      if (group.cwd) {
        const parts = group.cwd.replace(/[\\/]+$/, "").split(/[\\/]/);
        const path = node("span", parts.length > 3 ? `…/${parts.slice(-2).join("/")}` : group.cwd, "group-path");
        path.title = group.cwd;
        heading.append(path);
      }
      const list = node("ol", "", "rows");
      list.setAttribute("aria-label", `${group.label} sessions`);
      list.append(...group.rows.map(sessionRow));
      section.append(heading, list);
      return section;
    });
    groupsRoot.replaceChildren(...sections);
    if (focusedId) groupsRoot.querySelector(`.session-select[data-session="${focusedId}"]`)?.focus();
    if (!rows.length) {
      status.textContent = query ? `No sessions match “${query}”.` : emptyHint();
    } else {
      const count = `${rows.length} ${rows.length === 1 ? "session" : "sessions"}`;
      status.textContent = `${query ? `${count} matching “${query}”` : count}${next ? " · more below" : ""}`;
    }
    if (next) more.hidden = false;
    else hideMore();
  }

  function showScope(visible) {
    if (state?.readScope !== "launch") {
      scopeNote.hidden = true;
      return;
    }
    const projectId = visible.find((row) => row.project_id)?.project_id;
    const name = projectId ? projectNames.get(projectId) : "";
    scopeNote.textContent = name ?
      `This server shows only ${name}. Start zeta serve with --read-scope home to see every project.` :
      "This server shows only sessions of its launch folder. Start zeta serve with --read-scope home to see every project.";
    scopeNote.hidden = false;
  }

  async function loadProjects(target) {
    if (!target.requests.includes("state_projects")) return;
    let cursor = null;
    for (let page = 0; page < maxProjectPages; page++) {
      const result = await target.rpc.call("state_projects", {limit: 200, ...(cursor && {cursor})});
      if (state !== target || !Array.isArray(result?.items)) return;
      for (const project of result.items) {
        if (typeof project?.project_id === "string" && typeof project.name === "string") {
          projectNames.set(project.project_id, project.name);
        }
      }
      cursor = result.next_cursor;
      if (!cursor) return;
    }
  }

  async function load({append = false} = {}) {
    const target = state;
    if (!target) return;
    const mine = ++seq;
    const startedAt = performance.now();
    setBusy(true);
    hideRetry();
    if (!append) status.textContent = query ? "Searching…" : "Loading sessions…";
    try {
      if (!target.projectsLoaded) {
        target.projectsLoaded = true;
        await loadProjects(target).catch(() => {});
      }
      const collected = append ? [...rows] : [];
      const seen = new Set(append ? seenIds : []);
      let cursor = append ? next : null;
      const count = append ? 1 : pages;
      let loaded = 0;
      for (let page = 0; page < count; page++) {
        const params = {limit: pageSize};
        if (cursor) params.cursor = cursor;
        if (query) params.query = query;
        const result = await target.rpc.call("state_sessions", params);
        if (state !== target || mine !== seq) return;
        if (!Array.isArray(result?.items)) throw new Error("Invalid session page");
        for (const item of result.items) {
          if (typeof item?.session_id !== "string") continue;
          seen.add(item.session_id);
          const row = catalogRow(item);
          if (target.readScope === "launch" && row.in_scope === false) continue;
          collected.push(row);
        }
        loaded++;
        cursor = typeof result.next_cursor === "string" ? result.next_cursor : null;
        if (!cursor) break;
      }
      rows = collected;
      seenIds = seen;
      next = cursor;
      pages = append ? pages + 1 : Math.max(1, loaded);
      delete groupsRoot.dataset.stale;
      showScope(rows);
      render();
      onRows(rows, {complete: !next && !query, seenIds: seen, startedAt});
    } catch {
      if (state !== target || mine !== seq) return;
      if (rows.length) {
        groupsRoot.dataset.stale = "true";
        status.textContent = "Could not load sessions · showing last loaded sessions (stale).";
      } else {
        groupsRoot.replaceChildren();
        hideMore();
        status.textContent = "Could not load sessions. Refresh or retry to try again.";
      }
      retry.hidden = false;
    } finally {
      if (state === target && mine === seq) setBusy(false);
    }
  }

  search.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      const value = search.value.trim().slice(0, 200);
      if (value === query) return;
      query = value;
      pages = 1;
      void load();
    }, searchDelayMs);
  });
  search.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && search.value) {
      event.preventDefault();
      search.value = "";
      search.dispatchEvent(new Event("input"));
    }
  });
  $("refresh").addEventListener("click", () => {
    if ($("refresh").getAttribute("aria-disabled") !== "true") void load();
  });
  retry.addEventListener("click", () => void load());
  more.addEventListener("click", () => {
    if (more.getAttribute("aria-disabled") !== "true" && next) void load({append: true});
  });

  return {
    attach(target) {
      state = target;
      seq++;
      clearTimeout(searchTimer);
      if (!target) {
        setBusy(false);
        return;
      }
      projectNames.clear();
      query = search.value.trim().slice(0, 200);
      return load();
    },
    // Offline: keep the last rows, marked stale, so a short blip does not reflow the list.
    offline(text) {
      state = null;
      seq++;
      setBusy(false);
      hideRetry();
      if (rows.length) {
        groupsRoot.dataset.stale = "true";
        status.textContent = text.stale;
      } else {
        status.textContent = text.empty;
      }
    },
    refresh() { return load(); },
    markCurrent(id) {
      currentId = id ?? null;
      for (const button of groupsRoot.querySelectorAll(".session-select")) {
        button.setAttribute("aria-current", String(button.dataset.session === currentId));
      }
    },
    get loading() { return loading; },
    get hasRows() { return rows.length > 0; },
  };
}

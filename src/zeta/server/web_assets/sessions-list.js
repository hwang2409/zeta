import {$, cwdBasename, sessionTitle} from "./transcript.js";

// The sessions home: every project of the home (or serve's launch project) as a group with its count and
// newest rows (`state_session_groups`), groups by latest activity; "n more in <project>" pages one group
// (`state_sessions {project_id}`). Search runs on the server (`state_sessions {query}`) as one flat list.
export const sessionsFeatures = [
  "state_read_v1", "state_sessions_query_v1", "state_session_groups_v1", "home_read_scope_v1", "session_in_scope",
];

const pageSize = 50;
const groupRows = 5;
const groupPageSize = 50;
const morePageSize = 20;
const refreshMs = 30000;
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
  // Home: server groups, each {key, projectId, label, count, rows, cursor, done}. Search: flat rows.
  let groups = [];
  let groupsNext = null;
  let groupPages = 1;
  let rows = [];
  let next = null;
  let pages = 1;
  let query = "";
  // Launch scope: the one group this server shows, as a `state_sessions` filter for search.
  let scopeFilter = null;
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

  function sessionRow(row, showFolder) {
    const item = node("li", "", "session");
    item.dataset.session = row.session_id;
    const [kind, label] = statusOf(row);
    item.dataset.status = kind;
    const button = node("button", "", "session-select");
    button.type = "button";
    button.tabIndex = -1;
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
    if (showFolder && row.cwd) meta.append(node("span", cwdBasename(row.cwd), "session-folder"));
    if (row.model) meta.append(node("span", row.model));
    meta.append(node("code", row.session_id.slice(0, 8), "session-id"));
    button.append(meta);
    button.setAttribute("aria-describedby", described.join(" "));
    button.onclick = () => onOpen(row);
    item.append(button);
    return item;
  }

  const projectLabel = (projectId) => (projectId ? projectNames.get(projectId) || "Project" : "No project");

  // Search results are one flat list; group them by the project each row names, in first-seen order.
  function searchGroups() {
    const byKey = new Map();
    for (const row of rows) {
      const key = row.project_id ? `p:${row.project_id}` : "none";
      if (!byKey.has(key)) byKey.set(key, {key, projectId: row.project_id, label: projectLabel(row.project_id), rows: []});
      byKey.get(key).rows.push(row);
    }
    return [...byKey.values()];
  }

  function groupSection(group, index) {
    const section = node("section", "", "session-group");
    const heading = node("h2", "", "group-title");
    heading.id = `group-${index}`;
    heading.append(node("span", group.label, "group-name"));
    if (Number.isSafeInteger(group.count)) {
      heading.append(node("span", `${group.count} ${group.count === 1 ? "session" : "sessions"}`, "group-count"));
    }
    section.setAttribute("aria-labelledby", heading.id);
    const list = node("ol", "", "rows");
    list.setAttribute("aria-labelledby", heading.id);
    list.append(...group.rows.map((row) => sessionRow(row, !group.projectId)));
    section.append(heading, list);
    const hidden = Number.isSafeInteger(group.count) ? group.count - group.rows.length : 0;
    if (hidden > 0 && !group.done) {
      const button = node("button", group.loadingMore ? "Loading…" : `${hidden} more in ${group.label}`, "group-more");
      button.type = "button";
      button.dataset.group = group.key;
      button.setAttribute("aria-disabled", String(Boolean(group.loadingMore)));
      button.onclick = () => void loadGroupMore(group);
      section.append(button);
    }
    return section;
  }

  function render() {
    const focused = groupsRoot.contains(document.activeElement) ? document.activeElement : null;
    const focusKey = focused?.dataset.session ? `s:${focused.dataset.session}` : focused?.dataset.group ? `g:${focused.dataset.group}` : "";
    const shown = query ? searchGroups() : groups;
    groupsRoot.replaceChildren(...shown.map(groupSection));
    rove();
    if (focusKey) {
      const [kind, id] = [focusKey.slice(0, 1), focusKey.slice(2)];
      const selector = kind === "s" ? `.session-select[data-session="${id}"]` : `.group-more[data-group="${CSS.escape(id)}"]`;
      groupsRoot.querySelector(selector)?.focus();
    }
    renderStatus();
  }

  function renderStatus() {
    const count = (n) => `${n} ${n === 1 ? "session" : "sessions"}`;
    const empty = query ? !rows.length : !groups.length;
    status.toggleAttribute("data-empty", empty);
    if (query) {
      status.textContent = rows.length ? `${count(rows.length)} matching “${query}”${next ? " · more below" : ""}` : `No sessions match “${query}”.`;
    } else if (empty) {
      status.textContent = emptyHint();
    } else {
      const total = groups.reduce((sum, group) => sum + group.count, 0);
      const projects = `${groups.length} ${groups.length === 1 ? "group" : "groups"}`;
      status.textContent = `${count(total)} in ${projects}${groupsNext ? " · more below" : ""}`;
    }
    more.textContent = query ? "Show more sessions" : "Show more projects";
    if (query ? next : groupsNext) more.hidden = false;
    else hideMore();
  }

  // One Tab stop in the list: the open row, else the first; arrows move between rows.
  function rove(target = null) {
    const buttons = [...groupsRoot.querySelectorAll(".session-select")];
    const active = target ?? buttons.find((button) => button.getAttribute("aria-current") === "true") ?? buttons[0];
    for (const button of buttons) button.tabIndex = button === active ? 0 : -1;
  }

  groupsRoot.addEventListener("keydown", (event) => {
    if (!event.target.classList?.contains("session-select")) return;
    const buttons = [...groupsRoot.querySelectorAll(".session-select")];
    const index = buttons.indexOf(event.target);
    const target = event.key === "ArrowDown" ? buttons[index + 1] : event.key === "ArrowUp" ? buttons[index - 1] :
      event.key === "Home" ? buttons[0] : event.key === "End" ? buttons.at(-1) : null;
    if (!target) return;
    event.preventDefault();
    rove(target);
    target.focus();
  });
  groupsRoot.addEventListener("focusin", (event) => {
    if (event.target.classList?.contains("session-select")) rove(event.target);
  });

  function showScope() {
    if (state?.readScope !== "launch") {
      scopeNote.hidden = true;
      return;
    }
    const rule = scopeFilter === null ? "the sessions of its launch folder" :
      scopeFilter.no_project ? "sessions that belong to no project (it was started outside a project folder)" :
      projectLabel(scopeFilter.project_id);
    scopeNote.textContent = `This server shows only ${rule}. Start zeta serve with --read-scope home to see every project.`;
    scopeNote.hidden = false;
  }

  async function loadProjects(target) {
    if (target.projectsLoaded || !target.requests.includes("state_projects")) return;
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
      if (!cursor) break;
    }
    // Set only after a full read, so Refresh retries a failed one.
    target.projectsLoaded = true;
  }

  function readRows(items, into, seen) {
    if (!Array.isArray(items)) throw new Error("Invalid session page");
    for (const item of items) {
      if (typeof item?.session_id !== "string" || seen.has(item.session_id)) continue;
      seen.add(item.session_id);
      const row = catalogRow(item);
      if (state?.readScope === "launch" && row.in_scope === false) continue;
      into.push(row);
    }
  }

  // Home: the first `count` pages of groups; a group the user opened further keeps its extra rows.
  async function fetchGroups(target, mine, {append, count}) {
    const previous = new Map(groups.map((group) => [group.key, group]));
    const collected = append ? [...groups] : [];
    let cursor = append ? groupsNext : null;
    let loaded = 0;
    for (let page = 0; page < count; page++) {
      const result = await target.rpc.call("state_session_groups", {rows: groupRows, limit: groupPageSize, ...(cursor && {cursor})});
      if (state !== target || mine !== seq) return null;
      if (!Array.isArray(result?.items)) throw new Error("Invalid group page");
      for (const item of result.items) {
        const projectId = typeof item?.project_id === "string" ? item.project_id : null;
        if (projectId && typeof item.name === "string") projectNames.set(projectId, item.name);
        const key = projectId ? `p:${projectId}` : "none";
        let groupRowsRead = [];
        readRows(item?.sessions, groupRowsRead, new Set());
        const kept = previous.get(key);
        let cursorMore;
        if (kept && kept.rows.length > groupRowsRead.length) {
          // A group the user opened further re-reads as many rows, so a session that is gone leaves it.
          const filter = projectId ? {project_id: projectId} : {no_project: true};
          const more = await target.rpc.call("state_sessions", {limit: Math.min(200, kept.rows.length), ...filter});
          if (state !== target || mine !== seq) return null;
          groupRowsRead = [];
          readRows(more?.items, groupRowsRead, new Set());
          cursorMore = typeof more?.next_cursor === "string" ? more.next_cursor : null;
        }
        collected.push({
          key, projectId, label: projectLabel(projectId), rows: groupRowsRead, cursor: cursorMore,
          count: Number.isSafeInteger(item?.session_count) ? item.session_count : groupRowsRead.length,
          done: cursorMore === null,
        });
      }
      loaded++;
      cursor = typeof result.next_cursor === "string" ? result.next_cursor : null;
      if (!cursor) break;
    }
    return {collected, cursor, loaded};
  }

  // Search: flat `state_sessions {query}` pages.
  async function fetchSearch(target, mine, {append, count}) {
    const collected = append ? [...rows] : [];
    const seen = new Set(collected.map((row) => row.session_id));
    let cursor = append ? next : null;
    let loaded = 0;
    for (let page = 0; page < count; page++) {
      const params = {limit: pageSize, query, ...(scopeFilter ?? {}), ...(cursor && {cursor})};
      const result = await target.rpc.call("state_sessions", params);
      if (state !== target || mine !== seq) return null;
      readRows(result?.items, collected, seen);
      loaded++;
      cursor = typeof result.next_cursor === "string" ? result.next_cursor : null;
      if (!cursor) break;
    }
    return {collected, cursor, loaded};
  }

  function loadFailed() {
    if (query ? rows.length : groups.length) {
      groupsRoot.dataset.stale = "true";
      status.textContent = "Could not load sessions · showing last loaded sessions (stale).";
    } else {
      groupsRoot.replaceChildren();
      hideMore();
      status.textContent = "Could not load sessions. Refresh or retry to try again.";
    }
    retry.hidden = false;
  }

  function shownRows() {
    return query ? rows : groups.flatMap((group) => group.rows);
  }

  async function load({append = false, quiet = false} = {}) {
    const target = state;
    if (!target) return;
    const mine = ++seq;
    const startedAt = performance.now();
    setBusy(!quiet);
    hideRetry();
    if (!append && !quiet) status.textContent = query ? "Searching…" : "Loading sessions…";
    try {
      await loadProjects(target).catch(() => {});
      if (state !== target || mine !== seq) return;
      if (query) {
        const read = await fetchSearch(target, mine, {append, count: append ? 1 : pages});
        if (!read) return;
        rows = read.collected;
        next = read.cursor;
        pages = append ? pages + 1 : Math.max(1, read.loaded);
      } else {
        const read = await fetchGroups(target, mine, {append, count: append ? 1 : groupPages});
        if (!read) return;
        groups = read.collected;
        groupsNext = read.cursor;
        groupPages = append ? groupPages + 1 : Math.max(1, read.loaded);
        if (!append && !groupsNext && !(await fillSmallHome(target, mine))) return;
        if (target.readScope === "launch" && groups.length === 1) {
          scopeFilter = groups[0].projectId ? {project_id: groups[0].projectId} : {no_project: true};
        }
      }
      delete groupsRoot.dataset.stale;
      showScope();
      render();
      const complete = !query && !groupsNext && groups.every((group) => group.rows.length >= group.count);
      const listedRows = shownRows();
      onRows(listedRows, {complete, seenIds: new Set(listedRows.map((row) => row.session_id)), startedAt, query});
    } catch {
      if (state === target && mine === seq && !quiet) loadFailed();
    } finally {
      if (state === target && mine === seq) setBusy(false);
    }
  }

  // The next page of one group, through `state_sessions {project_id}` (or `no_project`).
  async function fetchGroupPage(target, group, limit) {
    const filter = group.projectId ? {project_id: group.projectId} : {no_project: true};
    const result = await target.rpc.call("state_sessions", {limit, ...filter, ...(group.cursor && {cursor: group.cursor})});
    if (state !== target || !groups.includes(group)) return;
    readRows(result?.items, group.rows, new Set(group.rows.map((row) => row.session_id)));
    group.cursor = typeof result.next_cursor === "string" ? result.next_cursor : null;
    group.done = !group.cursor;
  }

  // A small home (at most one page of sessions) or a single group reads like a plain list: every group
  // gets up to a page of rows, so "n more" appears only where a project really has more. False: superseded.
  async function fillSmallHome(target, mine) {
    const total = groups.reduce((sum, group) => sum + group.count, 0);
    if (groups.length !== 1 && total > pageSize) return true;
    for (const group of groups) {
      if (group.rows.length >= group.count || group.cursor !== undefined) continue;
      await fetchGroupPage(target, group, pageSize);
      if (state !== target || mine !== seq) return false;
    }
    return true;
  }

  // "n more in <project>".
  async function loadGroupMore(group) {
    const target = state;
    if (!target || group.loadingMore) return;
    group.loadingMore = true;
    render();
    try {
      // The first page starts at the group's newest row, so it also covers the rows already shown.
      const limit = group.cursor === undefined ? Math.min(200, group.rows.length + morePageSize) : morePageSize;
      await fetchGroupPage(target, group, limit);
      rememberRows(target);
    } catch {
      if (state === target) status.textContent = `Could not load more sessions of ${group.label}. Try again.`;
    } finally {
      group.loadingMore = false;
      if (state === target) render();
    }
  }

  function rememberRows(target) {
    if (state !== target) return;
    const listedRows = shownRows();
    onRows(listedRows, {complete: false, seenIds: new Set(listedRows.map((row) => row.session_id)), startedAt: performance.now(), query});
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
    if (more.getAttribute("aria-disabled") !== "true" && (query ? next : groupsNext)) void load({append: true});
  });
  // Outside activity (another process, a TUI turn) reorders the home; re-read it while the tab is visible.
  setInterval(() => {
    if (state && !loading && !query && document.visibilityState === "visible" && !groups.some((group) => group.loadingMore)) {
      void load({quiet: true});
    }
  }, refreshMs);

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
      scopeFilter = null;
      query = search.value.trim().slice(0, 200);
      return load();
    },
    // Offline: keep the last rows, marked stale, so a short blip does not reflow the list.
    offline(text) {
      state = null;
      seq++;
      setBusy(false);
      hideRetry();
      if (shownRows().length) {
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
      if (!groupsRoot.contains(document.activeElement)) rove();
    },
  };
}

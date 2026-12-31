import {$} from "./transcript.js";
import {isTerminal} from "./child-replay.js";

export const childName = (row) => row.description || row.agent_type || row.run_id;

function runNumber(runId) {
  if (typeof runId !== "string") return Number.POSITIVE_INFINITY;
  const tail = runId.slice(runId.lastIndexOf(":") + 1);
  const parsed = Number.parseInt(tail, 10);
  return Number.isSafeInteger(parsed) && String(parsed) === tail ? parsed : Number.POSITIVE_INFINITY;
}

export function compareSiblings(a, b) {
  const na = runNumber(a.run_id), nb = runNumber(b.run_id);
  if (na !== nb) return na - nb;
  return String(a.run_id ?? "").localeCompare(String(b.run_id ?? ""));
}

const stateMatches = {
  running: (row) => !isTerminal(row.status),
  failed: (row) => row.status === "failed",
  done: (row) => isTerminal(row.status) && row.status !== "failed",
};

// One level per parent run (null is the root), read lazily: a branch is read when it opens.
// `levels` maps a parent id to {rows: Map, status: "loading" | "ready" | "missing" | "error", partial}.
// Branches start collapsed, except a running run with nested runs. Rows are one-line buttons
// with one tab stop for the whole tree (roving tabindex); arrow keys move, open, and close.
export function childTree({select, expand}) {
  const list = $("child-tree");
  const overrides = new Map(); // run id -> open, set by the user
  let signature, levels = new Map(), selected, meta = {}, filter = {text: "", state: ""}, sortMode = "order";
  let rovingId = null;
  const hasNested = (row) => (Number.isInteger(row.child_count) && row.child_count > 0) ||
    Boolean(levels.get(row.run_id)?.rows.size);
  const defaultOpen = (row) => !isTerminal(row.status);
  const isOpen = (row) => hasNested(row) && (overrides.get(row.run_id) ?? defaultOpen(row));
  const filtering = () => Boolean(filter.text || filter.state);
  function matches(row) {
    if (filter.state && !stateMatches[filter.state]?.(row)) return false;
    if (!filter.text) return true;
    const needle = filter.text.toLowerCase();
    return childName(row).toLowerCase().includes(needle) || String(row.run_id).toLowerCase().includes(needle);
  }
  function hasRunning(row, depth = 0) {
    if (!isTerminal(row.status)) return true;
    if (depth > 64) return false;
    const childLevel = levels.get(row.run_id);
    if (!childLevel) return false;
    for (const child of childLevel.rows.values()) {
      if (hasRunning(child, depth + 1)) return true;
    }
    return false;
  }
  const sorted = (level) => [...(level?.rows.values() ?? [])].sort((a, b) => {
    if (sortMode === "running") {
      const diff = Number(hasRunning(b)) - Number(hasRunning(a));
      if (diff !== 0) return diff;
    }
    return compareSiblings(a, b);
  });
  // With a filter, a row shows when it or a loaded descendant matches.
  function visibleUnderFilter(row, depth = 0) {
    if (matches(row)) return true;
    if (depth > 64) return false;
    return sorted(levels.get(row.run_id)).some((child) => visibleUnderFilter(child, depth + 1));
  }
  function setRoving(id) {
    rovingId = id;
    for (const button of list.querySelectorAll("button[data-select]")) {
      button.tabIndex = button.dataset.run === id ? 0 : -1;
    }
  }
  function render() {
    // A branch opened because its run was running stays open when the run finishes.
    for (const level of levels.values()) {
      for (const row of level.rows.values()) {
        if (!overrides.has(row.run_id) && hasNested(row) && defaultOpen(row)) overrides.set(row.run_id, true);
      }
    }
    const {approvals} = meta;
    const key = JSON.stringify([selected, filter, sortMode, [...overrides], [...levels].map(([parent, level]) => [
      parent, level.status, Boolean(level.partial), sorted(level).map((r) => [
        r.run_id, childName(r), r.status, r.child_count ?? null,
        Boolean(approvals?.has(r.run_id) && !isTerminal(r.status)),
      ]),
    ])]);
    if (key === signature) return;
    signature = key;
    const active = list.contains(document.activeElement) ? document.activeElement.dataset.run : null;
    const fragment = document.createDocumentFragment();
    let count = 0;
    function note(parent, text) {
      const li = document.createElement("li");
      li.className = "help child-level-note";
      li.textContent = text;
      parent.append(li);
    }
    function level(parentId, parent, depth) {
      const current = levels.get(parentId);
      if (!current || current.status === "loading" && !current.rows.size) {
        if (parentId !== null) note(parent, "Loading nested runs…");
        return;
      }
      if (current.status === "missing") { note(parent, "This run is no longer listed."); return; }
      if (current.status === "error" && !current.rows.size) { note(parent, current.error); return; }
      if (parentId !== null && current.status === "ready" && !current.rows.size) {
        note(parent, "No readable child runs yet.");
        return;
      }
      for (const row of sorted(current)) {
        if (!filtering() || visibleUnderFilter(row)) branch(row, parent, depth);
      }
      if (current.partial) note(parent, `First ${current.rows.size.toLocaleString()} runs shown.`);
    }
    function branch(row, parent, depth) {
      count++;
      const li = document.createElement("li"), line = document.createElement("div");
      li.dataset.run = row.run_id;
      line.className = "child-row";
      if (filtering() && !matches(row)) line.dataset.context = "true";
      const nested = hasNested(row) && depth < 64;
      const open = nested && (isOpen(row) || filtering() && sorted(levels.get(row.run_id)).some((c) => visibleUnderFilter(c)));
      if (nested) {
        const toggle = document.createElement("button");
        toggle.type = "button";
        toggle.tabIndex = -1;
        toggle.className = "child-toggle";
        toggle.textContent = open ? "−" : "+";
        toggle.dataset.run = row.run_id;
        toggle.dataset.toggle = "true";
        toggle.setAttribute("aria-label", `Nested runs under ${childName(row)}`);
        toggle.setAttribute("aria-expanded", String(open));
        toggle.onclick = () => setOpen(row.run_id, !open);
        line.append(toggle);
      } else {
        const spacer = document.createElement("span");
        spacer.className = "child-toggle-spacer";
        line.append(spacer);
      }
      const selectRun = document.createElement("button");
      selectRun.type = "button";
      selectRun.dataset.run = row.run_id;
      selectRun.dataset.select = "true";
      selectRun.title = childName(row);
      const label = document.createElement("bdi");
      label.textContent = childName(row);
      selectRun.append(label);
      selectRun.setAttribute("aria-current", String(row.run_id === selected));
      if (nested) selectRun.dataset.expanded = String(open);
      selectRun.onclick = () => select(row.run_id);
      selectRun.onfocus = () => setRoving(row.run_id);
      const waitingApproval = Boolean(meta.approvals?.has(row.run_id) && !isTerminal(row.status));
      const status = document.createElement("span");
      status.className = waitingApproval ? "tag child-approval" : row.status === "failed" ? "tag child-failed" : "tag";
      status.textContent = waitingApproval ? "waiting for approval" : (row.status ?? "Unknown");
      status.id = `child-row-status-${count}`;
      selectRun.setAttribute("aria-describedby", status.id);
      line.append(selectRun, status);
      li.append(line);
      if (open) {
        const group = document.createElement("ul");
        li.append(group);
        level(row.run_id, group, depth + 1);
      }
      parent.append(li);
    }
    level(null, fragment, 0);
    if (filtering() && !count && levels.get(null)?.rows.size) note(fragment, "No loaded runs match this filter.");
    list.replaceChildren(fragment);
    const buttons = [...list.querySelectorAll("button[data-select]")];
    // The tab stop: the focused row, else the selected run, else the last focused row.
    const keep = buttons.find((b) => b.dataset.run === (active ?? selected)) ??
      buttons.find((b) => b.dataset.run === rovingId) ?? buttons[0];
    setRoving(keep?.dataset.run ?? null);
    if (active) {
      const target = list.querySelector(`button[data-select][data-run="${CSS.escape(active)}"]`);
      (target ?? keep)?.focus({preventScroll: true});
      if (document.activeElement === document.body) $("child-refresh").focus({preventScroll: true});
    }
  }
  function setOpen(id, open) {
    overrides.set(id, open);
    if (open) expand(id);
    render();
  }
  list.addEventListener("keydown", (ev) => {
    const button = ev.target.closest?.("button[data-select]");
    if (!button || ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
    const buttons = [...list.querySelectorAll("button[data-select]")];
    const index = buttons.indexOf(button);
    const id = button.dataset.run;
    const move = (target) => { if (target) { ev.preventDefault(); target.focus(); target.scrollIntoView({block: "nearest"}); } };
    if (ev.key === "ArrowDown") move(buttons[index + 1]);
    else if (ev.key === "ArrowUp") move(buttons[index - 1]);
    else if (ev.key === "Home") move(buttons[0]);
    else if (ev.key === "End") move(buttons.at(-1));
    else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      if (button.dataset.expanded === "false") setOpen(id, true);
      else if (button.dataset.expanded === "true") {
        const first = button.closest("li").querySelector(":scope > ul button[data-select]");
        if (first) first.focus();
      }
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      if (button.dataset.expanded === "true") setOpen(id, false);
      else button.closest("li").parentElement.closest("li")?.querySelector(":scope > .child-row button[data-select]")?.focus();
    }
  });
  return {
    update(nextLevels, id, nextMeta = {}) {
      levels = nextLevels;
      selected = id;
      meta = nextMeta;
      render();
    },
    setFilter(next) {
      filter = next;
      render();
    },
    setSort(mode) {
      sortMode = mode === "running" ? "running" : "order";
      render();
    },
    // Open branches that show now, in tree order: the ones a refresh reads again.
    openBranches() {
      const out = [];
      const walk = (parentId, depth) => {
        for (const row of sorted(levels.get(parentId))) {
          if (depth < 64 && isOpen(row)) { out.push(row.run_id); walk(row.run_id, depth + 1); }
        }
      };
      walk(null, 0);
      return out;
    },
    open(id) { overrides.set(id, true); },
    reset() { overrides.clear(); rovingId = null; sortMode = "order"; signature = undefined; },
    show(id) {
      list.querySelector(`button[data-select][data-run="${CSS.escape(id ?? "")}"]`)?.scrollIntoView({block: "center"});
    },
    focus(id) {
      const button = list.querySelector(`button[data-select][data-run="${CSS.escape(id ?? "")}"]`) ??
        list.querySelector("button[data-select][tabindex='0']");
      (button?.offsetHeight ? button : $("child-refresh")).focus();
    },
  };
}

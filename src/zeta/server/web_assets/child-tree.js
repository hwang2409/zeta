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

// Native nested lists and disclosure buttons: Tab moves through visible runs,
// Enter/Space selects or expands. No synthetic ARIA tree focus model.
export function childTree(select) {
  const list = $("child-tree");
  const collapsed = new Set();
  let signature, buttons = new Map();
  let listed, discovered, selected, lastMeta;
  function update(next, nested, id, meta = {}) {
    listed = next;
    discovered = nested;
    selected = id;
    lastMeta = meta;
    const {stale, hints, approvals} = meta;
    const rows = listed && new Map([...discovered, ...listed]);
    const values = [...(rows?.values() ?? [])].sort(compareSiblings);
    const key = JSON.stringify([id, [...collapsed].sort(), values.map((r) => [
      r.run_id, r.parent_run_id, childName(r), r.status,
      Boolean(stale?.has(r.run_id)), Boolean(hints?.has(r.run_id)),
      Boolean(approvals?.has(r.run_id) && !isTerminal(r.status)),
    ])]);
    if (key === signature) return;
    signature = key;
    const active = list.contains(document.activeElement) ? document.activeElement : null;
    buttons = new Map();
    const byParent = new Map();
    for (const row of values) {
      const siblings = byParent.get(row.parent_run_id) ?? [];
      siblings.push(row);
      byParent.set(row.parent_run_id, siblings);
    }
    const visited = new Set();
    function branch(row, parent, depth) {
      if (visited.has(row.run_id)) return;
      visited.add(row.run_id);
      const li = document.createElement("li"), line = document.createElement("div");
      line.className = "child-row";
      const isStale = Boolean(stale?.has(row.run_id));
      if (isStale) line.dataset.stale = "true";
      const selectRun = document.createElement("button");
      selectRun.type = "button";
      const label = document.createElement("bdi");
      label.textContent = childName(row);
      selectRun.append(label);
      selectRun.dataset.run = row.run_id;
      selectRun.setAttribute("aria-current", String(row.run_id === id));
      selectRun.onclick = () => select(row.run_id);
      const status = document.createElement("span");
      const waitingApproval = Boolean(approvals?.has(row.run_id) && !isTerminal(row.status));
      status.className = waitingApproval ? "tag child-approval" : row.status === "failed" ? "tag child-failed" : "tag";
      status.textContent = waitingApproval ? "waiting for approval" :
        isStale ? `last known · ${row.status ?? "Unknown"}` : (row.status ?? "Unknown");
      status.id = `child-row-status-${visited.size}`;
      selectRun.setAttribute("aria-describedby", status.id);
      const children = byParent.get(row.run_id) ?? [];
      let toggle;
      li.append(line);
      if (children.length && depth < 64) {
        const group = document.createElement("ul");
        group.id = `child-branch-${visited.size}`;
        group.hidden = collapsed.has(row.run_id);
        toggle = document.createElement("button");
        toggle.type = "button";
        toggle.textContent = group.hidden ? "+" : "−";
        toggle.dataset.run = row.run_id;
        toggle.dataset.toggle = "true";
        toggle.setAttribute("aria-label", `Nested runs under ${childName(row)}`);
        toggle.setAttribute("aria-expanded", String(!group.hidden));
        toggle.setAttribute("aria-controls", group.id);
        toggle.onclick = () => {
          if (collapsed.has(row.run_id)) collapsed.delete(row.run_id);
          else collapsed.add(row.run_id);
          update(listed, discovered, selected, lastMeta);
        };
        line.append(toggle);
        li.append(group);
        for (const child of children) branch(child, group, depth + 1);
      }
      line.append(selectRun, status);
      if (!children.length && hints?.has(row.run_id)) {
        const noteRow = document.createElement("div");
        noteRow.className = "child-row-note";
        const hint = document.createElement("span");
        hint.className = "tag child-hint";
        hint.textContent = "has children";
        noteRow.append(hint);
        line.append(noteRow);
      }
      buttons.set(row.run_id, {selectRun, toggle});
      parent.append(li);
    }
    const fragment = document.createDocumentFragment();
    for (const row of byParent.get(null) ?? []) branch(row, fragment, 0);
    // Missing ancestors can occur in a bounded or changing list. Do not invent parentage.
    for (const row of values) {
      if (!visited.has(row.run_id) && !rows.has(row.parent_run_id)) {
        branch(row, fragment, 0);
        const label = document.createElement("span");
        label.className = "help";
        label.textContent = "Ancestor not in list";
        fragment.lastChild.firstChild.append(label);
      }
    }
    list.replaceChildren(fragment);
    if (active) {
      const row = buttons.get(active.dataset.run);
      (active.dataset.toggle ? row?.toggle : row?.selectRun)?.focus({preventScroll: true});
      if (document.activeElement === document.body) $("child-refresh").focus({preventScroll: true});
    }
  }
  return {
    update,
    isCollapsed(id) { return collapsed.has(id); },
    reset() { collapsed.clear(); },
    focus(id) {
      const button = buttons.get(id)?.selectRun;
      (button?.offsetHeight ? button : $("child-refresh")).focus();
    },
  };
}

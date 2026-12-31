import {$, sessionTitle} from "./transcript.js";

export const resumeFeatures = ["resume_candidates_v1"];

const maxRows = 3;
const dateFormat = new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeStyle: "short"});

function node(tag, text, className) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (className) el.className = className;
  return el;
}

export function resumeView(onResume, lookupSession = null) {
  const panel = $("resume-panel");
  let state = null;
  let seq = 0;
  let opening = false;
  let lastRows = [];
  let lastComplete = true;

  const disclosure = node("details", "", "resume-disclosure");
  disclosure.id = "resume-disclosure";
  const summary = node("summary", "Resume", "resume-summary");
  summary.id = "resume-title";
  const help = node("p", "Takes ownership of a stored session with unfinished child work.", "help resume-help");
  help.id = "resume-help";
  const list = node("ol", "", "resume-rows");
  list.id = "resume-rows";
  list.setAttribute("aria-label", "Sessions to resume");
  const more = node("p", "More in the session list.", "help resume-more");
  more.id = "resume-more";
  more.hidden = true;
  disclosure.replaceChildren(summary, help, list, more);
  if (panel) panel.replaceChildren(disclosure);

  function clear() {
    if (!panel) return;
    lastRows = [];
    lastComplete = true;
    disclosure.open = false;
    list.replaceChildren();
    list.hidden = true;
    more.hidden = true;
    panel.hidden = true;
  }

  function setOpening(active) {
    opening = active;
    if (!panel) return;
    for (const button of list.querySelectorAll(".resume-action")) {
      button.disabled = active;
    }
  }

  function renderRow(row, index) {
    const item = node("li", "", "resume-row");
    item.dataset.session = row.session_id;
    const head = node("div", "", "row-head");
    const listed = lookupSession?.(row.session_id);
    const merged = listed ? {...listed, ...row, name: row.name || listed.name} : row;
    const titleText = sessionTitle(merged);
    const title = node("span", titleText, "resume-name");
    title.id = `resume-name-${index}`;
    title.title = titleText;
    const button = node("button", "Resume", "resume-action");
    button.type = "button";
    button.dataset.session = row.session_id;
    button.setAttribute("aria-describedby", title.id);
    button.disabled = opening;
    button.onclick = async () => {
      if (opening) return;
      setOpening(true);
      try {
        await onResume?.(row);
      } finally {
        setOpening(false);
      }
    };
    head.append(title, button);
    item.append(head);

    const meta = node("div", "", "meta");
    const count = row.unfinished_children;
    if (Number.isSafeInteger(count) && count > 0) {
      meta.append(node("span", `${count} unfinished ${count === 1 ? "child" : "children"}`, "tag resident"));
    }
    const latest = typeof row.latest_child === "string" ? row.latest_child.trim() : "";
    if (latest) {
      const latestNode = node("span", `Latest: ${latest}`, "resume-latest");
      latestNode.title = latest;
      meta.append(latestNode);
    }
    const updated = row.updated_at ? new Date(row.updated_at) : null;
    if (updated && Number.isFinite(updated.valueOf())) {
      const time = node("time", dateFormat.format(updated));
      time.dateTime = updated.toISOString();
      meta.append(time);
    }
    if (row.session_id) {
      const shortId = node("code", row.session_id.slice(0, 8), "session-id");
      shortId.title = row.session_id;
      meta.append(shortId);
    }
    if (meta.childElementCount) item.append(meta);
    return item;
  }

  function render(rows, complete) {
    if (!panel) return;
    lastRows = rows;
    lastComplete = complete;
    const visible = rows.slice(0, maxRows);
    const incomplete = complete === false;
    if (!visible.length && !incomplete) {
      clear();
      return;
    }
    summary.textContent = visible.length ?
      `Resume ${visible.length} ${visible.length === 1 ? "session" : "sessions"}` :
      "Resume sessions";
    list.replaceChildren(...visible.map((row, index) => renderRow(row, index)));
    list.hidden = !visible.length;
    more.hidden = !incomplete;
    panel.hidden = false;
  }

  function supported(next) {
    return Boolean(
      next?.connected &&
      next.role === "controller" &&
      Array.isArray(next.features) &&
      next.features.includes("resume_candidates_v1") &&
      Array.isArray(next.requests) &&
      next.requests.includes("resume_candidates"),
    );
  }

  async function refresh() {
    const target = state;
    const currentSeq = ++seq;
    if (!supported(target)) {
      clear();
      return;
    }
    try {
      const result = await target.rpc.call("resume_candidates", {});
      if (state !== target || currentSeq !== seq) return;
      const rows = Array.isArray(result?.sessions)
        ? result.sessions.filter((row) => row && typeof row.session_id === "string" && row.session_id)
        : [];
      render(rows, result?.complete !== false);
    } catch {
      if (state === target && currentSeq === seq) clear();
    }
  }

  return {
    attach(next) {
      state = next ?? null;
      seq++;
      opening = false;
      if (!supported(state)) {
        clear();
        return;
      }
      void refresh();
    },
    refresh() {
      if (supported(state)) void refresh();
    },
    rerender() {
      if (!panel || panel.hidden) return;
      render(lastRows, lastComplete);
    },
  };
}

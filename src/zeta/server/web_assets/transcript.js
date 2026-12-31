export const $ = (id) => document.getElementById(id);

function element(tag, className, text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text;
  return node;
}

function entry(row) {
  const li = element("li", "entry");
  li.dataset.kind = row.kind;
  if (row.kind === "tool") {
    const details = element("details", "tool");
    const summary = element("summary");
    summary.append(element("strong"), element("span"));
    const body = element("div", "tool-body");
    body.append(element("p", "entry-label", "Arguments"), element("pre", "tool-output"),
      element("p", "entry-label", "Output"), element("pre", "tool-output"));
    details.append(summary, body);
    li.append(details);
  } else {
    li.append(element("p", "entry-label", {user: "You", assistant: "Assistant", notice: "Session"}[row.kind]),
      element("p", "entry-text"));
  }
  return li;
}

function render(li, row) {
  if (row.kind === "tool") {
    const [summary, body] = li.firstChild.children;
    summary.firstChild.textContent = row.name;
    summary.lastChild.textContent = row.state;
    body.children[1].textContent = row.args || "Not available";
    body.children[3].textContent = row.text || "No output";
  } else {
    if (row.kind === "user") {
      li.firstChild.textContent = row.dropped ? "You · dropped" : "You";
      if (row.dropped) li.dataset.dropped = "true";
      else delete li.dataset.dropped;
    }
    li.lastChild.textContent = row.text;
  }
}

export function transcriptView() {
  const layout = document.querySelector(".layout");
  const scroll = $("transcript-scroll");
  $("skip").addEventListener("click", () => { layout.dataset.pane = "catalog"; });
  const list = $("entries");
  const nodes = new Map();
  let visible;
  let scheduled = false;
  let model;
  let follow = true;
  let pendingAnchor = null;
  const bottom = () => { scroll.scrollTop = scroll.scrollHeight; };
  scroll.addEventListener("scroll", () => {
    if (scroll.offsetHeight) follow = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 32;
  });
  function flush() {
    scheduled = false;
    if (visible !== model) {
      if (list.contains(document.activeElement)) scroll.focus();
      list.replaceChildren();
      nodes.clear();
      visible = model;
    }
    for (const [key, previous] of nodes) {
      if (!model?.entries.has(key)) {
        if (previous.li.contains(document.activeElement)) scroll.focus();
        previous.li.remove();
        nodes.delete(key);
      }
    }
    for (const [key, row] of model?.entries ?? []) {
      const previous = nodes.get(key);
      if (previous?.row === row) continue;
      const li = previous?.li ?? entry(row);
      render(li, row);
      if (!previous) list.append(li);
      nodes.set(key, {row, li});
    }
    $("transcript-empty").hidden = nodes.size !== 0;
    if (pendingAnchor && nodes.size) {
      const target = nodes.get(pendingAnchor.key)?.li;
      if (target) {
        const scrollRect = scroll.getBoundingClientRect();
        const rect = target.getBoundingClientRect();
        scroll.scrollTop += (rect.top - scrollRect.top) + pendingAnchor.offset;
        follow = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 32;
      } else {
        follow = true;
        bottom();
      }
      pendingAnchor = null;
    } else if (follow) bottom();
  }
  return {
    show(session) {
      layout.classList.toggle("in-session", Boolean(session));
      if (!session) return;
      layout.dataset.pane = "transcript";
      $("session-head").hidden = false;
      $("session-title").textContent = session.name || "Untitled session";
      $("session-meta").textContent = [session.session_id, [session.provider, session.model].filter(Boolean).join(" / ")].filter(Boolean).join(" · ");
    },
    catalog() {
      layout.dataset.pane = "catalog";
      (document.querySelector('.session-select[aria-current="true"]') ?? $("catalog")).focus();
    },
    captureAnchor() {
      if (!nodes.size || !scroll.offsetHeight) return null;
      if (follow) return {follow: true, anchor: null};
      const scrollRect = scroll.getBoundingClientRect();
      let chosen = null;
      for (const [key, {li}] of nodes) {
        const rect = li.getBoundingClientRect();
        if (rect.bottom > scrollRect.top) {
          chosen = {key, offset: scrollRect.top - rect.top};
          break;
        }
      }
      if (!chosen) {
        const last = [...nodes.entries()].at(-1);
        if (last) chosen = {key: last[0], offset: scrollRect.top - last[1].li.getBoundingClientRect().top};
      }
      return {follow: false, anchor: chosen};
    },
    update(next, empty, reset = false, anchor = null) {
      if (anchor) {
        pendingAnchor = anchor;
        follow = false;
      } else if (reset) {
        pendingAnchor = null;
        follow = true;
      }
      model = next;
      $("transcript-empty").textContent = empty;
      if (!scheduled) {
        scheduled = true;
        requestAnimationFrame(flush);
      }
    },
    latest() { pendingAnchor = null; follow = true; bottom(); },
  };
}

import {renderMarkdown} from "./markdown.js";
import {renderToolCard} from "./diff.js";

export const $ = (id) => document.getElementById(id);
export const phoneMedia = "(max-width: 44rem), (max-height: 30rem)";
const startDateFormat = new Intl.DateTimeFormat(undefined, {dateStyle: "medium"});

export function cwdBasename(cwd) {
  if (typeof cwd !== "string") return "";
  const trimmed = cwd.trim().replace(/[\\/]+$/, "");
  if (!trimmed) return cwd.trim() ? "/" : "";
  const parts = trimmed.split(/[\\/]/);
  return parts.at(-1) || trimmed;
}

export function sessionTitle(row) {
  if (!row) return "Untitled session";
  const name = typeof row.name === "string" ? row.name.trim() : "";
  if (name) return name;
  const preview = typeof row.first_message_preview === "string"
    ? row.first_message_preview.replace(/\s+/g, " ").trim()
    : "";
  if (preview) return preview;
  const base = cwdBasename(row.cwd);
  const stamp = row.created_at || row.updated_at;
  const date = stamp ? new Date(stamp) : null;
  const dateText = date && Number.isFinite(date.valueOf()) ? startDateFormat.format(date) : "";
  if (base && dateText) return `${base} · ${dateText}`;
  if (base) return base;
  if (dateText) return `Session · ${dateText}`;
  return "Untitled session";
}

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
    li.append(element("details", "tool"));
  } else if (row.kind === "assistant") {
    li.append(element("p", "entry-label", "Assistant"), element("div", "entry-text entry-markdown"));
  } else {
    li.append(element("p", "entry-label", {user: "You", notice: "Session"}[row.kind]),
      element("p", "entry-text"));
  }
  return li;
}

function render(li, row, {canCopy = false, onCopyToDraft = null, hasEarlier = false, canLoadEarlier = false, onLoadEarlier = null} = {}) {
  if (row.kind === "tool") {
    renderToolCard(li.firstChild, row, {hasEarlier, canLoadEarlier, onLoadEarlier});
  } else if (row.kind === "assistant") {
    renderMarkdown(li.children[1], row.text);
  } else {
    if (row.kind === "user") {
      li.firstChild.textContent = row.dropped ? "You · dropped" : "You";
      if (row.dropped) li.dataset.dropped = "true";
      else delete li.dataset.dropped;
    }
    li.children[1].textContent = row.text;
    const existingAction = li.querySelector(".entry-action");
    if (row.kind === "notice" && row.droppedText && canCopy && onCopyToDraft) {
      const btn = existingAction ?? element("button", "entry-action", "Copy to draft");
      btn.type = "button";
      btn.onclick = () => onCopyToDraft(row.droppedText);
      if (!existingAction) li.append(btn);
    } else if (existingAction) {
      existingAction.remove();
    }
  }
}

export function transcriptView(onCopyToDraft = null, onLoadEarlier = null) {
  const layout = document.querySelector(".layout");
  const scroll = $("transcript-scroll");
  const catalog = $("catalog");
  // On a phone the list and the transcript share the screen; Back returns to the same list position.
  let catalogScroll = 0;
  const showTranscriptPane = () => {
    if (layout.dataset.pane !== "transcript") catalogScroll = catalog.scrollTop;
    delete layout.dataset.panel;
    layout.dataset.pane = "transcript";
  };
  const list = $("entries");
  const nodes = new Map();
  let visible;
  let scheduled = false;
  let model;
  let canCopyDraft = false;
  let hasEarlier = false;
  let canLoadEarlier = false;
  let shownSession = null;
  let follow = true;
  let pendingAnchor = null;
  const newBelow = $("new-below");
  const bottom = () => { scroll.scrollTop = scroll.scrollHeight; };
  const hideNewBelow = () => {
    if (newBelow.hidden) return;
    if (document.activeElement === newBelow) scroll.focus({preventScroll: true});
    newBelow.hidden = true;
  };
  scroll.addEventListener("scroll", () => {
    if (!scroll.offsetHeight) return;
    follow = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 32;
    if (follow) hideNewBelow();
  });
  // A layout change (rotation, phone to desktop width) keeps a reader who was at the bottom there.
  new ResizeObserver(() => { if (follow && scroll.offsetHeight) bottom(); }).observe(scroll);
  newBelow.onclick = () => { hideNewBelow(); $("latest").click(); };
  function flush() {
    scheduled = false;
    const sameModel = visible === model;
    let grew = false;
    if (visible !== model) {
      hideNewBelow();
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
    let lastKey = null;
    if (sameModel) for (const key of model?.entries.keys() ?? []) lastKey = key;
    for (const [key, row] of model?.entries ?? []) {
      const previous = nodes.get(key);
      // Only tool cards read the earlier-page state; other rows must not re-render when it toggles.
      const earlierChanged = row.kind === "tool" &&
        (previous?.hasEarlier !== hasEarlier || previous?.canLoadEarlier !== canLoadEarlier);
      if (previous?.row === row && previous?.canCopy === canCopyDraft && !earlierChanged) continue;
      const li = previous?.li ?? entry(row);
      render(li, row, {canCopy: canCopyDraft, onCopyToDraft, hasEarlier, canLoadEarlier, onLoadEarlier});
      if (!previous) list.append(li);
      grew ||= sameModel && (!previous || key === lastKey);
      nodes.set(key, {row, li, canCopy: canCopyDraft, hasEarlier, canLoadEarlier});
    }
    $("transcript-empty").hidden = nodes.size !== 0;
    if (pendingAnchor && nodes.size) {
      let target = typeof pendingAnchor.key === "string" ? nodes.get(pendingAnchor.key)?.li : null;
      if (!target && typeof pendingAnchor.key === "string" && pendingAnchor.key.startsWith("delivery:")) {
        const deliveryId = pendingAnchor.key.slice(9).split(":")[0];
        for (const {row, li} of nodes.values()) {
          if (row.kind === "user" && row.deliveryId === deliveryId) { target = li; break; }
        }
      }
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
    else if (grew && scroll.offsetHeight) newBelow.hidden = false;
  }
  return {
    show(session, {reveal = false, keepHidden = false} = {}) {
      if (!keepHidden) layout.classList.toggle("in-session", Boolean(session));
      if (!session) { shownSession = null; return; }
      if (shownSession !== session) {
        shownSession = session;
        if (!keepHidden) showTranscriptPane();
        delete $("transcript").dataset.headOpen;
        $("head-toggle")?.setAttribute("aria-expanded", "false");
        $("open-approvals")?.setAttribute("aria-expanded", "false");
        } else if (reveal) showTranscriptPane();
      $("session-head").hidden = false;
      $("session-title").textContent = sessionTitle(session);
      $("session-meta").textContent = [session.session_id, [session.provider, session.model].filter(Boolean).join(" / ")].filter(Boolean).join(" · ");
    },
    catalog() {
      delete layout.dataset.panel;
      $("open-approvals")?.setAttribute("aria-expanded", "false");
      layout.classList.remove("in-session");
      const wasTranscript = layout.dataset.pane === "transcript";
      layout.dataset.pane = "catalog";
      if (wasTranscript && catalogScroll && !catalog.scrollTop) catalog.scrollTop = catalogScroll;
      (document.querySelector('.session-select[aria-current="true"]') ?? $("catalog-title")).focus({preventScroll: true});
    },
    captureAnchor() {
      if (!nodes.size || !scroll.offsetHeight) return null;
      if (follow) return {follow: true, anchor: null};
      const scrollRect = scroll.getBoundingClientRect();
      let chosen = null;
      for (const [key, {li}] of nodes) {
        if (typeof key !== "string" || !key) continue;
        const rect = li.getBoundingClientRect();
        if (rect.bottom > scrollRect.top) {
          chosen = {key, offset: scrollRect.top - rect.top};
          break;
        }
      }
      if (!chosen) {
        for (const [key, {li}] of [...nodes.entries()].reverse()) {
          if (typeof key !== "string" || !key) continue;
          chosen = {key, offset: scrollRect.top - li.getBoundingClientRect().top};
          break;
        }
      }
      return {follow: false, anchor: chosen};
    },
    update(next, empty, reset = false, anchor = null, {canCopy = false, hasEarlier: earlier = false, canLoadEarlier: canEarlier = false} = {}) {
      if (anchor) {
        pendingAnchor = anchor;
        follow = false;
      } else if (reset) {
        pendingAnchor = null;
        follow = true;
      }
      model = next;
      canCopyDraft = Boolean(canCopy);
      hasEarlier = Boolean(earlier);
      canLoadEarlier = Boolean(canEarlier);
      $("transcript-empty").textContent = empty;
      if (!scheduled) {
        scheduled = true;
        requestAnimationFrame(flush);
      }
    },
    latest() { pendingAnchor = null; follow = true; bottom(); },
  };
}

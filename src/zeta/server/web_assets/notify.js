import {$, sessionTitle} from "./transcript.js";

export const notifyFeatures = ["operator_notification_v1"];

export const notifyKindText = {
  completion: "Turn finished",
  error: "Turn failed",
  approval: "Approval needed",
};

const maxNotices = 10;
const timeFormat = new Intl.DateTimeFormat(undefined, {timeStyle: "short"});

function isTabHidden() {
  return document.visibilityState === "hidden" || document.hidden === true;
}

function unavailableReason() {
  if (window.isSecureContext === false) {
    return "Browser alerts require a secure context (HTTPS or localhost). Tab title count still works.";
  }
  if (typeof window.Notification !== "function") {
    return "Browser alerts are unavailable in this browser. Tab title count still works.";
  }
  return "";
}

export function notifyView(onOpenSession = null, isViewingSession = null) {
  const control = $("alerts-control");
  const enableBtn = $("enable-alerts");
  const statusEl = $("alerts-status");
  const statusLine = $("alerts-line");
  let dismissed = "";
  const section = $("live-notices");
  const list = $("live-notices-rows");
  const clearBtn = $("clear-notices");

  let enabled = false;
  let requesting = false;
  let unread = 0;
  let noticeSeq = 0;
  const notices = [];

  // The view owns the title; this keeps only the unread count in front of it.
  function updateTitle() {
    const base = document.title.replace(/^\(\d+\)\s+/, "");
    document.title = unread > 0 ? `(${unread}) ${base}` : base;
  }

  // One dismissible line under the masthead; a dismissed text stays hidden for this tab.
  function setStatus(text) {
    statusEl.textContent = text;
    statusEl.title = text;
    statusLine.hidden = !text || text === dismissed;
  }

  function clearTitleCount() {
    if (unread === 0) return;
    unread = 0;
    updateTitle();
  }

  function renderControls() {
    if (!control || !enableBtn || !statusEl || !statusLine) return;
    control.hidden = !enabled;
    if (!enabled) {
      setStatus("");
      return;
    }
    const reason = unavailableReason();
    if (reason) {
      enableBtn.textContent = "Enable alerts";
      enableBtn.disabled = true;
      setStatus(reason);
      return;
    }
    const perm = window.Notification.permission;
    if (perm === "granted") {
      enableBtn.textContent = "Alerts enabled";
      enableBtn.disabled = true;
      setStatus("");
    } else if (perm === "denied") {
      enableBtn.textContent = "Enable alerts";
      enableBtn.disabled = true;
      setStatus("Browser alerts are blocked for this site. Tab title count still works.");
    } else {
      enableBtn.textContent = requesting ? "Requesting…" : "Enable alerts";
      enableBtn.disabled = requesting;
      setStatus("");
    }
  }

  function renderNotices() {
    if (!section || !list) return;
    section.hidden = !enabled || notices.length === 0;
    if (section.hidden) {
      list.replaceChildren();
      return;
    }
    const items = notices.map((entry) => {
      const li = document.createElement("li");
      li.className = "live-notice";
      li.dataset.kind = entry.kind;
      li.dataset.session = entry.sessionId;

      const title = document.createElement("strong");
      title.textContent = entry.fixedText;

      const meta = document.createElement("p");
      meta.className = "meta";
      const sessionSpan = document.createElement("span");
      sessionSpan.textContent = entry.label;
      const stamp = document.createElement("time");
      stamp.dateTime = entry.time.toISOString();
      stamp.textContent = timeFormat.format(entry.time);
      meta.append(sessionSpan, " · ", stamp);

      const actions = document.createElement("div");
      actions.className = "actions";
      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.textContent = "Open session";
      openBtn.onclick = () => { void onOpenSession?.(entry.sessionId); };

      const dismissBtn = document.createElement("button");
      dismissBtn.type = "button";
      dismissBtn.textContent = "Dismiss notice";
      dismissBtn.onclick = () => {
        const index = notices.findIndex((candidate) => candidate.id === entry.id);
        if (index >= 0) {
          notices.splice(index, 1);
          renderNotices();
        }
      };

      actions.append(openBtn, dismissBtn);
      li.append(title, meta, actions);
      return li;
    });
    list.replaceChildren(...items);
  }

  $("alerts-dismiss")?.addEventListener("click", () => {
    dismissed = statusEl.textContent;
    statusLine.hidden = true;
    (enableBtn && !control.hidden ? enableBtn : $("catalog-title")).focus();
  });
  enableBtn?.addEventListener("click", async () => {
    if (!enabled || requesting) return;
    if (unavailableReason()) {
      renderControls();
      return;
    }
    if (window.Notification.permission !== "default") {
      renderControls();
      return;
    }
    requesting = true;
    renderControls();
    try {
      await window.Notification.requestPermission();
    } catch {
      /* Permission prompt failed or was dismissed; reflect current permission state. */
    } finally {
      requesting = false;
      renderControls();
    }
  });

  clearBtn?.addEventListener("click", () => {
    notices.length = 0;
    renderNotices();
  });

  window.addEventListener("focus", clearTitleCount);
  document.addEventListener("visibilitychange", () => {
    if (!isTabHidden()) clearTitleCount();
  });

  return {
    attach(state) {
      enabled = Boolean(state?.features?.includes("operator_notification_v1"));
      if (!enabled) {
        notices.length = 0;
        clearTitleCount();
      }
      renderControls();
      renderNotices();
    },
    receive(frame, session = null) {
      if (!enabled || frame?.event !== "operator_notification") return false;
      const kind = frame.data?.kind;
      const sessionId = frame.session_id;
      if (typeof sessionId !== "string" || !sessionId || !Object.hasOwn(notifyKindText, kind)) return false;
      const fixedText = notifyKindText[kind];
      const label = sessionTitle(session);
      const hidden = isTabHidden();

      if (hidden) {
        unread += 1;
        updateTitle();
      }

      if (!unavailableReason() && window.Notification.permission === "granted" && (hidden || !document.hasFocus())) {
        try {
          // The OS alert can show on a lock screen: name the session, never its first prompt.
          const body = sessionTitle(session && {...session, first_message_preview: null});
          const alert = new window.Notification(fixedText, {body, tag: sessionId});
          alert.onclick = () => {
            window.focus?.();
            clearTitleCount();
            void onOpenSession?.(sessionId);
            alert.close?.();
          };
        } catch {
          /* Keep title count and in-page notice when OS alert creation fails. */
        }
      }

      const viewingHere = Boolean(!hidden && document.hasFocus() && isViewingSession?.(sessionId));
      if (!viewingHere) {
        notices.unshift({id: ++noticeSeq, kind, fixedText, sessionId, label, time: new Date()});
        if (notices.length > maxNotices) notices.length = maxNotices;
        renderNotices();
      }
      return true;
    },
    clearTitleCount,
  };
}

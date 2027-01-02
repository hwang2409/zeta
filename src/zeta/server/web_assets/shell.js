import {$} from "./transcript.js";

// The app shell: the nav (a rail on desktop, a bottom bar on phones), the current view, the identity
// panel in the masthead, and the app height that keeps the composer above an on-screen keyboard.
export function shell() {
  const items = new Map([...$("app-nav").querySelectorAll(".nav-item")].map((item) => [item.dataset.view, item]));
  const identityToggle = $("identity-toggle");
  const identityPanel = $("identity-panel");

  function setView(view) {
    document.body.dataset.view = view;
    for (const [name, item] of items) {
      if (name === view) item.setAttribute("aria-current", "page");
      else item.removeAttribute("aria-current");
    }
  }

  function closeIdentity(focus = false) {
    if (identityPanel.hidden) return;
    identityPanel.hidden = true;
    identityToggle.setAttribute("aria-expanded", "false");
    if (focus) identityToggle.focus();
  }
  identityToggle.addEventListener("click", () => {
    if (!identityPanel.hidden) return closeIdentity();
    identityPanel.hidden = false;
    identityToggle.setAttribute("aria-expanded", "true");
  });
  document.addEventListener("keydown", (event) => {
    // A dialog opened from the menu (Devices) takes its own Escape and returns focus to its opener.
    if (event.key === "Escape" && !identityPanel.hidden && !document.querySelector("dialog[open]")) closeIdentity(true);
  });
  document.addEventListener("pointerdown", (event) => {
    if (!identityPanel.contains(event.target) && !identityToggle.contains(event.target)) closeIdentity();
  });

  // iOS keeps the layout viewport under the keyboard; size the app to the visual viewport instead.
  const viewport = window.visualViewport;
  if (viewport) {
    const fit = () => {
      document.documentElement.style.setProperty("--app-height", `${Math.round(viewport.height)}px`);
      if (viewport.offsetTop > 0 && document.documentElement.scrollTop > 0) window.scrollTo(0, 0);
    };
    viewport.addEventListener("resize", fit);
    viewport.addEventListener("scroll", fit);
    fit();
  }

  return {
    setView,
    offer(view, offered) {
      const item = items.get(view);
      if (item) item.hidden = !offered;
    },
    closeIdentity,
  };
}

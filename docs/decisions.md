# Decisions in the TUI

A top-level orchestrator calls `request_attention` when it needs a decision
that only the user can make. The request stores a small atomic JSON record in
the session's `attention/` directory and the orchestrator keeps working. The
context in `why` must be self-contained; the orchestrator does not repeat that
it is waiting.

You answer these decisions inside the TUI you already use, not a separate tool.

## The status-bar count and the popup

When one or more live sessions have an open decision, the status bar shows a
compact count, for example `● 2 decisions`. The count disappears when nothing
is pending. Press `Ctrl+T` or run `/decisions` to open the decisions popup.

`Ctrl+T` is the default and is a remappable action (`open-decisions`). It
shadows the Emacs transpose-char chord; if you edit in Emacs mode and want
transpose back, remap it in your keybindings file (for example
`open-decisions = "c-b"`). `/decisions` always opens the same popup.

The popup is a finder-style overlay. It lists one row per open decision with
the asking session's project and id, the title, a short `why`, and any offered
options. Move with `↑/↓` (or `j/k`). For the selected decision:

- Press a number `1`–`9` to stage one of the offered options.
- Press `a` to type one short line, then Enter to stage it.
- Press `Enter` to discuss the decision (see below).
- Press `Esc` to close the popup. This never switches sessions.

A quick answer (an option or a typed line) is staged while the popup stays open.
The TUI delivers each staged answer as its own inbox message, naming its item
with `in_reply_to`, when you answer the last item or close the popup, then
closes those items. Quick answers work for
decisions from any live session. If you answer an orchestrator's pending
decision in the main chat, the orchestrator can call `resolve_attention` with
the attention id and answer to close its own item without sending an inbox
message.

## Answering with an inbox message

You can also answer from any session with a user inbox message that names the
item: `/inbox send --in-reply-to <attention id> <project> reply <title> -- <answer>`
(serve clients use `project_inbox_send` with `in_reply_to`). The session that
owns the item closes it with your message text as the decision and shows a
`closed <id> ... by user reply` notice. If the owner is dead, the next live
session of that project closes it. The first user reply wins; a later one
changes nothing and the owner shows that it arrived after the item was
resolved.

Only a message you send closes an item. A message from an agent (also one with
delegated authority) or from a relay that names the item is shown as an
unverified reply: the item stays open, and its `/decisions` row shows one dim
`unverified reply:` line per message (the newest 5) with the sender and message
id, never its text.

A reply that cannot close the item (empty, over 32,000 bytes, an item with a
staged popup answer, or a home below the needed storage epoch) is refused, and
the owner shows the reason. A refused reply to the item of a dead owner gives no
notice anywhere; the item stays open in `/decisions` and `state_attention`, so
answer it again.

`/decisions closed` lists the items of the project closed by a reply in the
last 7 days, newest first, with the session and message that closed each one.
The popup shows the same items, at most 5, under a non-selectable
`closed by reply` footer.

The inbox `done` directory keeps only the newest 100 messages. A reply to a dead
owner's item, in a project with no live session, can be pruned before a
successor starts; the item then stays open and you answer it again.

## Discussing a decision

Discussing opens (or reopens) a read-only discussion fork for the decision and
shows it in the TUI. The fork is created from the original session's active
branch at the exact recorded entry. Crucially, the discussion does **not**
affect the orchestrator: the main runtime stays live in the same process. Its
in-flight turn, background child agents, background tasks, notifications, and
inbox all keep running while the fork is shown. The fork has read-only tools
plus `resolve_attention`; it cannot edit, write, run shell, spawn agents, or
start background tasks.

The fork and the main runtime are two runtimes in one process; the TUI shows
one at a time and input goes to the shown one. While the fork is shown, any new
main-runtime notification is still processed by the main runtime and surfaced
as a `◆ main` indicator in the fork's status bar.

While in a fork, the TUI shows a `discussion · fork of <orchestrator>` header
and the subagent view (open it from the composer) lists two special entries:

- `discussion: <title>` — this fork.
- `(main)` — the asking orchestrator.

Select `(main)` and press Enter to return to the orchestrator and close the
fork. The main runtime is re-shown with its state intact; it was never torn
down. If you already sent a decision, the fork closes immediately. If you have
not, the TUI asks once (`leave without a decision? the item stays open`); press
Enter again to leave or `Esc` to stay (which also re-arms the next prompt). An
item left open can be discussed again later with a fresh fork from the same
point.

Discussion forks are excluded from project memory and search, exactly as
before.

## Scope

This is local to one Zeta home. It does not provide cross-machine delivery,
external notifications, editable forks, or multiple decisions per item. If a
decision's target session is not running when a quick answer is sent, the
targeted message waits in that session's inbox until it resumes; it is never
delivered to another session.

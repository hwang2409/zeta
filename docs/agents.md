# Agents and orchestration

Custom agent profiles are Markdown files in `~/.zeta/agents/` or
`<project>/.zeta/agents/`. Their YAML frontmatter defines the profile. For
example, a worker that can converse with its parent uses:

```yaml
---
name: worker
description: Implements one bounded contract
accepts_follow_ups: true
---
```

`accepts_follow_ups` defaults to `false` for custom profiles. Set it to
`true` when a worker or reviewer should accept follow-ups. Packaged `general`
and `run` agents accept follow-ups; packaged `explore` and `plan` agents do
not.

## Profile frontmatter

The Markdown body after the frontmatter is appended to the child's prompt.
Frontmatter fields:

| field | type, default | meaning |
| --- | --- | --- |
| `name` | string, required | Profile name; one word without spaces or `/`. |
| `description` | string, required | Shown to the parent when it chooses an agent type. |
| `model` | string, parent model | Model for the child. The `agent` call's `model` argument overrides it. Cannot be combined with `model_class`. An unknown model logs a warning, and the child uses the parent's model. |
| `model_class` | string, none | Name of a model class from `[model_classes]` in `~/.zeta/settings.toml` (or the built-in `default` class). Cannot be combined with `model` or `harness`. When a child's provider is held, failover picks the next model in the class on another provider. |
| `tools` | list or comma-separated string, all child-allowed tools | Tools the child may use. When omitted, the child gets every tool except `inbox` and the attention tools, and without `agent` when `allow_delegation` is `false`. Claude Code names (`Read`, `Edit`, `Write`, `Bash`, `WebFetch`, `WebSearch`, `TodoWrite`) map to zeta tools. Spawning fails if a listed tool is unavailable, or if the list names `agent` while `allow_delegation` is `false`, or names `inbox` or an attention tool. Zeta adds `ask_parent` for children that accept follow-ups and `finish` and `agent_handoff` for explicit-finish children automatically. |
| `allow_delegation` | bool, `true` | `false` removes the `agent` tool from the child. |
| `accepts_follow_ups` | bool, `false` | A background child stays available for `agent_send` and receives `ask_parent`. |
| `explicit_finish` | bool, `false` | The child must call `finish` to complete; see below. |
| `max_turns` | positive integer, unlimited | Default turn limit for the child. The `agent` call's `max_turns` overrides it. |
| `max_child_depth` | integer 0-5, inherited | Caps the nesting depth for this child and its descendants. The cap is the lower of this value and the parent's limit. Depth counts from the root session at 0, and an agent can spawn children only while its depth is below the cap. The root limit comes from `[agents].max_depth`: default 3, at most 5. |
| `requires_cwd` | bool, `false` | The `agent` call must pass `cwd`; without it the call fails instead of inheriting the parent's directory. |

Sources: `src/zeta/skills/agent_catalog.py` (`build_agent`),
`src/zeta/skills/discovery.py`, `src/zeta/agent/budget.py`, and
`src/zeta/agent/runner.py`.

## Explicit finish

Explicit finish applies to a background child only when all of these are
true:

- the global `~/.zeta/settings.toml` sets `[agents] explicit_finish = true`
  (project settings cannot set it);
- the profile has `explicit_finish: true`;
- the profile has `accepts_follow_ups: true`.

`[agents]` settings are read when a session starts. Editing `explicit_finish`
or `max_depth` in a running session has no effect until you start a new
session or restart zeta. Profile files in `agents/` are re-read live and apply
to the next spawn. A child keeps the eligibility it had when spawned,
including after it is resumed.

A turn that ends without calling `finish` does not complete the child. The
child becomes `idle` and waits for follow-ups. Zeta reminds it once when a
turn ends with text (not after a recoverable error) and nudges it after 10 idle minutes. It sends at most three
reminders and nudges per run (reset when a child is resumed after a restart). `finish` takes `status`
(`done`/`blocked`/`failed`), `summary`, and the optional `head_sha` and
`verdict`. The tool is refused while the child owns running tasks or child
agents, has unread notifications, or has an unanswered `ask_parent` question.
No packaged agent enables it. See
[explicit completion for background subagents](child-finish-tool.md) for the
design and its implementation status.

The TUI `/runs` command lists every live background child that accepts
follow-ups, including its agent type. When viewing an eligible child, plain
text entered in the composer is sent to that child; slash commands still go to
the main session.

The parent sends a message with `agent_send`. Delivery occurs at the child's
next turn boundary, never during a tool call. Eligible background children also
receive `ask_parent`. It records one durable `child_question` notification for
the direct parent and returns immediately. The child continues its work. The
parent answers with an ordinary `agent_send` message and can reference the
notification's `question_id` in that message. If the direct parent has ended,
the question is routed to the next live ancestor. A pending question is
withdrawn when its child finishes or is canceled.

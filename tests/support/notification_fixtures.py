from __future__ import annotations


def notification_payloads() -> dict[str, dict[str, object]]:
    return {
        "agent_completion": {
            "origin": "notification",
            "kind": "agent_completion",
            "child_instance_id": "root:1",
            "child_session_path": "/sessions/root/agents/1",
            "description": "worker",
            "status": "completed",
            "text": "done",
        },
        "child_recovered": {
            "origin": "notification",
            "kind": "child_recovered",
            "logical_id": "child-recovered:root:1:1",
            "child_instance_id": "root:1",
            "episode": 1,
            "child_session_path": "/sessions/root/agents/1",
            "description": "worker",
            "text": "child recovered",
            "display_only": True,
        },
        "child_suspended": {
            "origin": "notification",
            "kind": "child_suspended",
            "logical_id": "child-suspended:root:1:1",
            "child_instance_id": "root:1",
            "episode": 1,
            "child_session_path": "/sessions/root/agents/1",
            "description": "worker",
            "text": "suspended: provider unavailable, retrying",
            "display_only": True,
            "code": "server_error",
            "next_retry_at": "2026-01-07T09:30:00+00:00",
        },
        "child_idle": {
            "origin": "notification",
            "kind": "child_idle",
            "child_instance_id": "root:1",
            "child_session_path": "/sessions/root/agents/1",
            "description": "worker",
            "status": "child_idle",
            "text": "waiting",
        },
        "child_hold": {
            "origin": "notification",
            "kind": "child_hold",
            "child_instance_id": "root:1",
            "child_session_path": "/sessions/root/agents/1",
            "description": "worker",
            "status": "held",
            "reason": "rate_limit",
            "until": "2026-01-07T09:30:00+00:00",
            "provider": "codex",
            "account": "codex:first",
            "retry_after": 524749.0,
            "text": "child root:1 is held by a provider rate limit",
        },
        "child_stall": {
            "origin": "notification",
            "kind": "child_stall",
            "child_instance_id": "root:1",
            "child_session_path": "/sessions/root/agents/1",
            "description": "worker",
            "status": "stalled",
            "last_progress_at": "2026-01-07T09:30:00Z",
            "stalled_seconds": 2040,
            "current_step": "running bash",
            "text": "child root:1 has made no progress for 34 min",
        },
        "task_exited": {
            "origin": "notification",
            "kind": "task_exited",
            "task_id": "task-1",
            "headline": "command finished",
            "exit_code": 0,
        },
        "project_inbox": {
            "origin": "notification",
            "kind": "project_inbox",
            "status": "new",
            "project_id": "project-1",
            "message_ids": ["message-1"],
            "text": "new project message",
        },
        "child_question": {
            "origin": "notification",
            "kind": "child_question",
            "child_instance_id": "root:1",
            "question_id": "question-1",
            "description": "worker",
            "status": "pending",
            "question": "continue?",
            "text": "worker asks a question",
        },
        "child_question_withdrawn": {
            "origin": "notification",
            "kind": "child_question_withdrawn",
            "child_instance_id": "root:1",
            "question_id": "question-1",
            "description": "worker",
            "status": "withdrawn",
            "text": "question withdrawn",
        },
    }


def bind_notice_owner(tree, child, run_id):
    """Install the notice owner for routing tests that don't spawn a runtime."""
    from zeta.agent.child_run_owner import ChildRunTransitionOwner

    owner = ChildRunTransitionOwner(child, "fixture")
    owner.run_id = run_id
    tree._runs[run_id] = owner
    return owner


def seed_completion_once(store, child_instance_id, **facts):
    return store.append_agent_notification_if_absent(store._agent_notification_data(child_instance_id, **facts))


def seed_completion(store, child_instance_id, **facts):
    """Seed transcript history, including duplicates when testing legacy replay."""
    return store._append_row("notification", store._agent_notification_data(child_instance_id, **facts))


def seed_child_idle(store, child_instance_id, *, child_session_path, description, text):
    return store._append_row("notification", {
        **notification_payloads()["child_idle"],
        "child_instance_id": child_instance_id,
        "child_session_path": child_session_path,
        "description": description,
        "text": text,
    })


def seed_child_question(store, *, child_instance_id, question_id, question):
    return store._append_row("notification", {
        **notification_payloads()["child_question"],
        "child_instance_id": child_instance_id,
        "question_id": question_id,
        "question": question,
    })

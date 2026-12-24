"""Presentation of the already validated, closed root authorization facts."""

import json


def _row_lines(row):
    lines = [f"  {key}: {json.dumps(row[key], sort_keys=True)}"
             for key in ("challenge_id", "capability", "device_id", "project_id", "expires_at", "state", "receipt_id")
             if key in row]
    lines.append(f"  confirmation_facts: {json.dumps(row['confirmation_facts'], sort_keys=True)}")
    if row["state"] == "pending":
        lines.append("  complete through the configured front door")
    return lines


def render_view_lines(label, view):
    if view["availability"] == "unavailable":
        return [f"{label}: unavailable ({view['code']})"]
    return [f"{label}:" if view["rows"] else f"{label}: none",
            *(line for row in view["rows"] for line in _row_lines(row))]


def render_event_lines(kind, data):
    if kind == "root_authorization_availability_changed":
        return [f"root authorization: {data['availability']}"]
    word = "required" if kind == "root_authorization_required" else "changed"
    return [f"root authorization {word}", *_row_lines(data)]

"""Shared reply syntax for parent answers to child questions."""

import re

_ANSWER_PATTERN = re.compile(r"^Re ([^:\s]+):(?:\s|$)")


def answer_question_id(message: str) -> str | None:
    if not message.startswith("Re "):
        return None
    match = _ANSWER_PATTERN.match(message)
    return match.group(1) if match is not None else None


def reply_prefix(question_id: str) -> str:
    return f"Re {question_id}: "

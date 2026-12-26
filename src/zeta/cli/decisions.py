"""User-invoked CLI for the typed Decisions client."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import TextIO


def add_subcommand(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "decisions",
        help="ask typed questions using the selected Codex OAuth account",
        description="Read text input and print the Decisions answers as a JSON array.",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  zeta decisions --input note.txt --questions questions.json\n"
            "  zeta decisions --account work --input note.txt --questions questions.json\n"
            "  printf '%s\\n' 'The sky is blue.' | zeta decisions \\\n"
            "    --question '{\"type\":\"predicate\",\"instructions\":\"Is the sky blue?\"}'\n\n"
            "Put each JSON object in a single shell argument. For example:\n"
            "  --question '{\"type\":\"choice\",\"instructions\":\"Pick one.\",\"choices\":[{\"value\":\"a\"},{\"value\":\"b\"}]}'\n"
            "  --question '{\"type\":\"score\",\"instructions\":\"Rate severity.\",\"levels\":[{\"label\":\"low\"},{\"label\":\"high\"}]}'"
        ),
    )
    parser.add_argument(
        "--input", default="-", metavar="FILE", help="UTF-8 text file; - for stdin (default)"
    )
    parser.add_argument(
        "--account", metavar="NAME", help="Codex account name or label (default: the Codex default account)"
    )
    questions = parser.add_mutually_exclusive_group(required=True)
    questions.add_argument("--questions", metavar="FILE", help="UTF-8 JSON file containing a question array")
    questions.add_argument(
        "--question", action="append", metavar="JSON", help="one JSON question object; repeat to ask more"
    )


def _read_input(stream: TextIO, max_chars: int) -> str | None:
    # Sized text reads keep the decoder incremental and count characters after newline handling.
    remaining = max_chars + 1
    chunks: list[str] = []
    while remaining and (chunk := stream.read(min(remaining, 65_536))):
        chunks.append(chunk)
        remaining -= len(chunk)
    return "".join(chunks) if remaining else None


def run(args: argparse.Namespace) -> int:
    try:
        from ..accounts import AccountError, AccountStore
        from ..codex import CodexBackendError
        from ..core.session import account_home, env_home
        from ..decisions import MAX_INPUT_TEXT_CHARS, DecisionsRequest, decide

        account = None
        if args.account is not None:
            try:
                account = AccountStore(account_home(env_home())).resolve_reference("codex", args.account)
            except (AccountError, ValueError) as exc:
                print(f"zeta decisions: {exc}", file=sys.stderr)
                return 1

        try:
            if args.input == "-":
                text = _read_input(sys.stdin, MAX_INPUT_TEXT_CHARS)
            else:
                with Path(args.input).open(encoding="utf-8") as stream:
                    text = _read_input(stream, MAX_INPUT_TEXT_CHARS)
        except (OSError, ValueError):
            print("zeta decisions: could not read input text", file=sys.stderr)
            return 2

        try:
            questions = (
                json.loads(Path(args.questions).read_text(encoding="utf-8"))
                if args.questions is not None
                else [json.loads(question) for question in args.question]
            )
        except OSError:
            print("zeta decisions: could not read the questions file", file=sys.stderr)
            return 2
        except (ValueError, RecursionError):
            print("zeta decisions: could not parse questions as UTF-8 JSON", file=sys.stderr)
            return 2

        try:
            if text is None:
                raise ValueError("input text exceeds the character limit")
            request: DecisionsRequest = {"input": text, "questions": questions}
            response = asyncio.run(decide(request, account=account))
        except ValueError:
            print("zeta decisions: invalid input or questions; see zeta decisions --help", file=sys.stderr)
            return 2
        except CodexBackendError as exc:
            # The client exposes only sanitized error messages.
            print(f"zeta decisions: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(response["answers"], indent=2))
        return 0
    except KeyboardInterrupt:
        return 130

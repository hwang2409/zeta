"""User-invoked CLI for the typed Decisions client."""

from __future__ import annotations

import argparse
import sys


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
    questions = parser.add_mutually_exclusive_group(required=True)
    questions.add_argument("--questions", metavar="FILE", help="UTF-8 JSON file containing a question array")
    questions.add_argument(
        "--question", action="append", metavar="JSON", help="one JSON question object; repeat to ask more"
    )


def run(args: argparse.Namespace) -> int:
    try:
        import asyncio
        from pathlib import Path

        import orjson

        from ..codex import CodexBackendError
        from ..decisions import DecisionsRequest, decide
        from ..protocol import _fast_json

        try:
            text = (
                sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            print("zeta decisions: could not read input text", file=sys.stderr)
            return 2

        try:
            questions = (
                _fast_json.loads(Path(args.questions).read_bytes())
                if args.questions is not None
                else [_fast_json.loads(question) for question in args.question]
            )
        except OSError:
            print("zeta decisions: could not read the questions file", file=sys.stderr)
            return 2
        except (ValueError, RecursionError):
            print("zeta decisions: could not parse questions as UTF-8 JSON", file=sys.stderr)
            return 2

        request: DecisionsRequest = {"input": text, "questions": questions}
        try:
            response = asyncio.run(decide(request))
        except ValueError:
            print("zeta decisions: invalid input or questions; see zeta decisions --help", file=sys.stderr)
            return 2
        except CodexBackendError as exc:
            # The client exposes only sanitized error messages.
            print(f"zeta decisions: {exc}", file=sys.stderr)
            return 1
        try:
            rendered = orjson.dumps(response["answers"], option=orjson.OPT_INDENT_2).decode("utf-8")
        except TypeError:
            import json

            rendered = json.dumps(response["answers"], indent=2)
        print(rendered)
        return 0
    except KeyboardInterrupt:
        return 130

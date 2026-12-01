"""Disposable fixture state. The agent sees only the GUI, never this module."""
from __future__ import annotations

import html
import secrets
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

BROWSER = "com.google.chrome.for.testing"
TEXTEDIT = "com.apple.TextEdit"
FINDER = "com.apple.finder"


@dataclass(frozen=True)
class Task:
    app: str
    prompt: str
    pages: tuple[str, ...] = ()
    submission: dict[str, list[str]] = field(default_factory=dict)
    initial: dict[str, str | None] = field(default_factory=dict)
    expected: dict[str, str | None] = field(default_factory=dict)
    typing: tuple[str, ...] = ()
    document: str = ""


def button(label: str, value: str) -> str:
    return f'<button name="target" value="{value}">{label}</button>'


TASKS = {
    "browser-click": Task(BROWSER, "Click the blue Confirm button exactly once.",
                         (button("Confirm", "confirm"),), {"target": ["confirm"]}),
    "browser-choice": Task(BROWSER, "Choose Quartz, not Topaz.",
                           (button("Topaz", "topaz") + button("Quartz", "quartz"),),
                           {"target": ["quartz"]}),
    "browser-form": Task(
        BROWSER, "Enter Mira Vale as the name, enter `orchid` as the code, and submit.",
        (('<label>Name <input name="name"></label><label>Code <input name="code"></label>'
         '<button>Submit</button>'),), {"name": ["Mira Vale"], "code": ["orchid"]},
        typing=("Mira Vale", "orchid"),
    ),
    "browser-dropdown": Task(
        BROWSER, "Choose the Large size from the dropdown and submit.",
        (('<label>Size <select name="size"><option>Small</option><option>Medium</option>'
         '<option>Large</option></select></label><button>Submit</button>'),), {"size": ["Large"]},
    ),
    "browser-scroll": Task(
        BROWSER, "Scroll down to Lantern 24 and select it once.",
        (''.join(f'<p class="item">{button(f"Lantern {i}", str(i))}</p>' for i in range(1, 31)),),
        {"target": ["24"]},
    ),
    "browser-navigate": Task(
        BROWSER, "Open Inventory, then the West wing, then reserve Bay Three.",
        ('<a href="1">Inventory</a>', '<a href="2">West wing</a>',
         button("Reserve Bay Two", "two") + button("Reserve Bay Three", "three")),
        {"target": ["three"]},
    ),
    "browser-wait": Task(
        BROWSER, "Click Load, wait for the records to appear, then confirm the Cedar record.",
        ('<button type="button" id="load">Load</button><div id="records" hidden>'
         + button("Confirm Maple", "maple") + button("Confirm Cedar", "cedar")
         + '</div><script>load.onclick=()=>{load.disabled=true;load.textContent="Loading…";'
           'setTimeout(()=>{records.hidden=false;load.hidden=true}, 6000)}</script>',),
        {"target": ["cedar"]},
    ),
    "textedit-fill": Task(
        TEXTEDIT, "In the blank file already open, write `The tide is low.` and save with Cmd+S.",
        initial={"tide.txt": ""}, expected={"tide.txt": "The tide is low."},
        typing=("The tide is low.",), document="tide.txt",
    ),
    "textedit-edit": Task(
        TEXTEDIT, "Replace the entire contents of `note.txt` with `Meet at the north gate.` and save.",
        initial={"note.txt": "Meet at the south gate."}, expected={"note.txt": "Meet at the north gate."},
        typing=("Meet at the north gate.",), document="note.txt",
    ),
    "finder-rename": Task(
        FINDER, "Rename `draft.txt` to `final.txt`. Keep its contents unchanged.",
        initial={"draft.txt": "draft evidence\n"}, expected={"final.txt": "draft evidence\n"},
        typing=("final", "final.txt"),
    ),
    "finder-folder": Task(
        FINDER, "Create a folder named `Archive` and move `memo.txt` into it by dragging.",
        initial={"memo.txt": "memo evidence\n"},
        expected={"Archive": None, "Archive/memo.txt": "memo evidence\n"}, typing=("Archive",),
    ),
    "finder-move-two": Task(
        FINDER, "Create a folder named `Reports`. Move `north.txt` and `south.txt` into it by "
        "dragging, but leave `index.txt` where it is.",
        initial={"north.txt": "north\n", "south.txt": "south\n", "index.txt": "index\n"},
        expected={"Reports": None, "Reports/north.txt": "north\n", "Reports/south.txt": "south\n",
                  "index.txt": "index\n"}, typing=("Reports",),
    ),
}


def seed(folder: Path, task: Task) -> None:
    folder.mkdir()
    for name, text in task.initial.items():
        path = folder / name
        if text is None:
            path.mkdir()
        else:
            path.write_text(text, encoding="utf-8")


def grade_files(folder: Path, task: Task) -> str | None:
    paths = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.name != ".DS_Store"}
    if paths.keys() != task.expected.keys():
        missing = sorted(task.expected.keys() - paths.keys())
        extra = paths.keys() - task.expected.keys()
        return f"fixture paths differ (missing {missing}, {len(extra)} unexpected)"
    for name, expected in task.expected.items():
        path = paths[name]
        if path.is_symlink() or (expected is None and not path.is_dir()):
            return f"incorrect file type: {name}"
        if expected is not None and (not path.is_file() or path.read_bytes() != expected.encode()):
            return f"incorrect file contents: {name}"
    return None


class WebFixture(HTTPServer):
    def __init__(self, task: Task):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.task = task
        token = secrets.token_hex(12)
        self.title = f"Zeta fixture {token}"
        self.prefix = f"/{token}/"
        self.url = f"http://127.0.0.1:{self.server_port}{self.prefix}"
        self.submissions: list[tuple[int, dict[str, list[str]]]] = []
        self.visited: set[int] = set()
        self.requests: list[dict] = []

    def grade(self) -> str | None:
        final = len(self.task.pages) - 1
        if self.visited != set(range(final + 1)):
            return "did not visit all fixture pages"
        if self.submissions != [(final, self.task.submission)]:
            return f"expected exactly one correct submission; found {len(self.submissions)} submissions"
        return None


class _Handler(BaseHTTPRequestHandler):
    server: WebFixture

    def _page(self) -> int | None:
        pages = {self.server.prefix + (str(i) if i else ""): i for i in range(len(self.server.task.pages))}
        return pages.get(self.path)

    def _html(self, body: str) -> None:
        content = (f"<!doctype html><meta charset=utf-8><title>{self.server.title}</title>"
                   "<style>body{font:22px system-ui;margin:52px}label,button{margin:10px}"
                   "button,input,select{font:inherit;padding:.4em}"
                   "button{background:#185abe;color:white;border:0;border-radius:5px}"
                   ".item{margin-bottom:110px}</style><h1>Zeta local eval fixture</h1>" + body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; form-action 'self'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        page = self._page()
        if page is None:
            self.send_error(404)
            return
        self.server.visited.add(page)
        self._html(f'<form method="post" action="{html.escape(self.path)}">'
                   + self.server.task.pages[page] + '</form>')

    def do_POST(self) -> None:
        page = self._page()
        length = self.headers.get("Content-Length", "")
        if not length.isascii() or not length.isdecimal() or len(length) > 4 or not 0 < int(length) <= 4096:
            self.send_error(400)
            return
        self.fields = parse_qs(self.rfile.read(int(length)).decode("ascii", errors="replace"), keep_blank_values=True)
        if page is None:
            self.send_error(400)
            return
        self.server.submissions.append((page, self.fields))
        self._html("<p>Submission recorded.</p>")

    def handle_one_request(self) -> None:
        self.fields: dict[str, list[str]] = {}
        self.command = self.path = None
        try:
            super().handle_one_request()
        finally:
            if self.command is not None and self.path is not None:
                path = self.path
                if path.startswith(self.server.prefix):
                    path = "/" + path.removeprefix(self.server.prefix)
                self.server.requests.append({"method": self.command, "path": path, "fields": self.fields})

    def log_message(self, *_args) -> None:
        pass

    def setup(self) -> None:
        self.request.settimeout(2)
        super().setup()


@contextmanager
def serve(task: Task):
    with WebFixture(task) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()

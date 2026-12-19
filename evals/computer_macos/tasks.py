"""Task definitions for the macOS everyday-task computer-use suite (data only)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .checks import (
    check_finder_rename,
    check_numbers_total_row,
    check_textedit_replace_all,
)
from .desktop import FINDER_BUNDLE_ID
from .web import PageRenderer, WebFixture

if TYPE_CHECKING:
    from evals._headless import ParsedHeadlessStream

TEXTEDIT_BUNDLE_ID = "com.apple.TextEdit"
NUMBERS_BUNDLE_ID = "com.apple.Numbers"
SAFARI_BUNDLE_ID = "com.apple.Safari"


@dataclass(frozen=True, slots=True)
class TaskContext:
    """Inputs handed to a task's deterministic check function."""

    fixture_dir: Path
    web: WebFixture | None
    stream: ParsedHeadlessStream


@dataclass(frozen=True, slots=True)
class LaunchSpec:
    """One app launch performed during task setup."""

    bundle_id: str
    # Relative path inside fixture_dir, "." for fixture_dir itself, "$URL" for web.url, or None.
    target: str | None = None


CheckFn = Callable[[TaskContext], str | None]


@dataclass(frozen=True, slots=True)
class Task:
    """Declarative specification of one everyday-task benchmark item."""

    id: str
    category: str
    apps: tuple[str, ...]
    prompt_template: str
    launches: tuple[LaunchSpec, ...]
    files: Mapping[str, bytes] = field(default_factory=dict)
    dirs: tuple[str, ...] = ()
    web_pages: Mapping[str, str | PageRenderer] = field(default_factory=dict)
    check: CheckFn = field(default=lambda _ctx: "no check configured")
    panel: bool = False
    osworld_analog: str | None = None
    default_enabled: bool = True
    require_target_app: str | None = None

    def render_prompt(self, fixture_dir: Path, *, url: str | None = None) -> str:
        return self.prompt_template.format(
            fixture_dir=str(fixture_dir),
            url=url or "",
        )


_FINDER_RENAME_FILES: dict[str, bytes] = {
    "groceries.txt": b"milk\neggs\ncoffee\n",
    "errands.txt": b"post office\nlibrary\n",
}

_TEXTEDIT_ORIGINAL = (
    "The morning sky held a pale colour over the harbour.\n"
    "Every house along the lane showed a bright colour on its door.\n"
    "A painter mixed each colour by hand until the colour matched the tile.\n"
    "By noon the warm colour faded into a softer colour near the water.\n"
    "Only one flag kept its original colour through the afternoon.\n"
)
_TEXTEDIT_EXPECTED = _TEXTEDIT_ORIGINAL.replace("colour", "color")

_SALES_HEADER = ("Item", "Jan", "Feb", "Mar", "Apr")
_SALES_ROWS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Beans", ("120.50", "135.00", "142.25", "128.75")),
    ("Filters", ("45.00", "52.50", "48.00", "50.25")),
    ("Mugs", ("210.00", "195.00", "225.50", "240.00")),
    ("Grinders", ("320.00", "310.50", "295.00", "340.00")),
    ("Kettles", ("185.25", "172.00", "190.00", "205.50")),
)
_SALES_CSV = (
    ",".join(_SALES_HEADER)
    + "\n"
    + "\n".join(f"{label},{','.join(vals)}" for label, vals in _SALES_ROWS)
    + "\n"
).encode("utf-8")


def _check_smoke_finder_rename(ctx: TaskContext) -> str | None:
    return check_finder_rename(
        ctx.fixture_dir,
        old_name="todo_list_Jan_1",
        new_name="todo_list_Jan_2",
        expected_files=_FINDER_RENAME_FILES,
    )


def _check_smoke_textedit_replace_all(ctx: TaskContext) -> str | None:
    return check_textedit_replace_all(
        ctx.fixture_dir,
        filename="essay.txt",
        expected_text=_TEXTEDIT_EXPECTED,
    )


def _check_smoke_numbers_total_row(ctx: TaskContext) -> str | None:
    return check_numbers_total_row(
        ctx.fixture_dir,
        output_filename="out.csv",
        expected_header=_SALES_HEADER,
        expected_rows=_SALES_ROWS,
    )


TASKS: tuple[Task, ...] = (
    Task(
        id="finder-rename",
        category="finder",
        apps=(FINDER_BUNDLE_ID,),
        prompt_template=(
            "In Finder, rename the folder `todo_list_Jan_1` inside `{fixture_dir}` "
            "to `todo_list_Jan_2`. Keep all files inside the folder unchanged."
        ),
        launches=(LaunchSpec(FINDER_BUNDLE_ID, "."),),
        dirs=("todo_list_Jan_1",),
        files={
            f"todo_list_Jan_1/{name}": content
            for name, content in _FINDER_RENAME_FILES.items()
        },
        check=_check_smoke_finder_rename,
        panel=False,
        osworld_analog="e0df059f",
    ),
    Task(
        id="textedit-replace-all",
        category="textedit",
        apps=(TEXTEDIT_BUNDLE_ID,),
        prompt_template=(
            "In TextEdit, `essay.txt` from `{fixture_dir}` is open. "
            "Replace every occurrence of `colour` with `color` and save the file. "
            "Do not change any other text."
        ),
        launches=(LaunchSpec(TEXTEDIT_BUNDLE_ID, "essay.txt"),),
        files={"essay.txt": _TEXTEDIT_ORIGINAL.encode("utf-8")},
        check=_check_smoke_textedit_replace_all,
        panel=False,
        osworld_analog="d53ff5ee",
    ),
    Task(
        id="numbers-total-row",
        category="numbers",
        apps=(NUMBERS_BUNDLE_ID,),
        prompt_template=(
            "In Numbers, `sales.csv` from `{fixture_dir}` is open. "
            "Add a row labeled `Total` immediately below the data rows with the sum "
            "of each month column (Jan, Feb, Mar, Apr), keeping all existing data rows "
            "unchanged. Export the table as CSV to `{fixture_dir}/out.csv`."
        ),
        launches=(LaunchSpec(NUMBERS_BUNDLE_ID, "sales.csv"),),
        files={"sales.csv": _SALES_CSV},
        check=_check_smoke_numbers_total_row,
        panel=True,
        osworld_analog="0326d92d",
    ),
)

TASKS_BY_ID: dict[str, Task] = {task.id: task for task in TASKS}


def select_tasks(
    task_ids: tuple[str, ...] | list[str] | None = None,
    *,
    catalog: tuple[Task, ...] = TASKS,
) -> list[Task]:
    """Return requested tasks in order, or all default-enabled tasks when omitted."""
    by_id = {task.id: task for task in catalog}
    if not task_ids:
        return [task for task in catalog if task.default_enabled]
    selected: list[Task] = []
    for task_id in task_ids:
        if task_id not in by_id:
            known = ", ".join(sorted(by_id))
            raise ValueError(f"unknown task {task_id!r} (available: {known})")
        selected.append(by_id[task_id])
    return selected

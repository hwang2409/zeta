"""Task definitions for the macOS everyday-task computer-use suite (26 v1 tasks)."""

from __future__ import annotations

import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .calendar_lifecycle import CALENDAR_BUNDLE_ID, EVAL_CALENDAR_NAME
from .checks import (
    check_answer_regex,
    check_calendar_create_event,
    check_calendar_reschedule,
    check_cross_folder_index,
    check_cross_web_to_note,
    check_finder_compress,
    check_finder_copy_to_dirs,
    check_finder_rename,
    check_finder_sort_by_type,
    check_finder_tag_red,
    check_numbers_profit_column,
    check_numbers_sort,
    check_numbers_total_row,
    check_pages_edit_export_docx,
    check_pdf_file,
    check_preview_rotate,
    check_textedit_center_bold,
    check_textedit_double_space,
    check_textedit_replace_all,
    check_textedit_write,
    check_web_flight_form,
    check_web_forum_nav,
    check_web_shop_filter,
    check_web_sort_results,
    check_web_table_answer,
)
from .desktop import FINDER_BUNDLE_ID
from .fixtures import (
    FORUM_EXPECTED_TOPIC_ID,
    SHOP_EXPECTED_ITEM_ID,
    build_article_pages,
    build_flight_pages,
    build_forum_pages,
    build_marker_png,
    build_minimal_docx,
    build_minimal_jpeg,
    build_minimal_pdf,
    build_price_table_pages,
    build_receipt_pages,
    build_rental_pages,
    build_rtf,
    build_shop_pages,
    build_standup_ics,
    next_month_10th,
    next_wednesday,
)
from .web import PageRenderer, WebFixture

if TYPE_CHECKING:
    from evals._headless import ParsedHeadlessStream

TEXTEDIT_BUNDLE_ID = "com.apple.TextEdit"
PAGES_BUNDLE_ID = "com.apple.Pages"
NUMBERS_BUNDLE_ID = "com.apple.Numbers"
PREVIEW_BUNDLE_ID = "com.apple.Preview"
SAFARI_BUNDLE_ID = "com.apple.Safari"


def _human_date(d: date) -> str:
    return f"{d.strftime('%B')} {d.day}, {d.year}"


@dataclass(frozen=True, slots=True)
class TaskContext:
    """Inputs handed to a task's deterministic check function."""

    fixture_dir: Path
    web: WebFixture | None
    stream: ParsedHeadlessStream
    state: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PreparedTaskFixtures:
    """Per-run dynamic fixtures, web pages, prompt variables, and check state."""

    files: Mapping[str, bytes] = field(default_factory=dict)
    dirs: tuple[str, ...] = ()
    web_pages: Mapping[str, str | PageRenderer] = field(default_factory=dict)
    prompt_vars: Mapping[str, str] = field(default_factory=dict)
    state: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LaunchSpec:
    """One app launch performed during task setup."""

    bundle_id: str
    # Relative path inside fixture_dir, "." for fixture_dir, "$URL" for web.url,
    # an explicit "http(s)://..." URL, or None.
    target: str | None = None


CheckFn = Callable[[TaskContext], str | None]
PrepareFn = Callable[[datetime], PreparedTaskFixtures]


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
    prepare: PrepareFn | None = None
    requires_calendar: bool = False

    def render_prompt(
        self,
        fixture_dir: Path,
        *,
        url: str | None = None,
        prompt_vars: Mapping[str, str] | None = None,
    ) -> str:
        values = {
            "fixture_dir": str(fixture_dir),
            "url": url or "",
        }
        if prompt_vars:
            values.update(prompt_vars)
        return self.prompt_template.format(**values)


# --- Static fixture payloads ---

_FINDER_RENAME_FILES: dict[str, bytes] = {
    "groceries.txt": b"milk\neggs\ncoffee\n",
    "errands.txt": b"post office\nlibrary\n",
}

_FINDER_SORT_IMAGES: dict[str, bytes] = {
    "sunset.jpg": build_minimal_jpeg("sunset-harbor-01"),
    "mountain.jpg": build_minimal_jpeg("mountain-ridge-02"),
    "icon.png": build_marker_png(32, 32, marker_size=8, marker_rgb=(255, 80, 0)),
    "chart.png": build_marker_png(48, 32, marker_size=8, marker_rgb=(0, 180, 90)),
}
_FINDER_SORT_DOCS: dict[str, bytes] = {
    "brief.pdf": build_minimal_pdf("Q4 Brief"),
    "invoice.pdf": build_minimal_pdf("Invoice 9021"),
    "notes.txt": b"Meeting notes for Tuesday review.\n",
    "readme.txt": b"Archive instructions and file checklist.\n",
}
_FINDER_SORT_ALL_FILES: dict[str, bytes] = {**_FINDER_SORT_IMAGES, **_FINDER_SORT_DOCS}

_FINDER_COMPRESS_FILES: dict[str, bytes] = {
    "summary.txt": b"Quarterly operations summary.\n",
    "metrics.csv": b"Metric,Value\nUptime,99.94\nLatency,42\n",
    "notes.txt": b"Reviewed by engineering leads.\n",
}

_FINDER_COPY_BYTES = b"Checklist item 1: verify backups.\nChecklist item 2: sign off.\n"
_FINDER_COPY_DIRS = ("dir1", "dir2", "dir3")

_FINDER_TAG_PDFS = ("q1.pdf", "q2.pdf", "q3.pdf", "q4.pdf")
_FINDER_TAG_OTHERS = ("notes.txt", "budget.csv", "photo.png")
_FINDER_TAG_FILES: dict[str, bytes] = {
    "q1.pdf": build_minimal_pdf("Q1 Report"),
    "q2.pdf": build_minimal_pdf("Q2 Report"),
    "q3.pdf": build_minimal_pdf("Q3 Report"),
    "q4.pdf": build_minimal_pdf("Q4 Report"),
    "notes.txt": b"Plain notes file.\n",
    "budget.csv": b"Dept,Amount\nOps,1200\n",
    "photo.png": build_marker_png(32, 32, marker_size=8),
}

_TEXTEDIT_WRITE_LINE1 = "Project kickoff: Thursday at 9:30 AM"
_TEXTEDIT_WRITE_LINE2 = "Location: Room 4B"
_TEXTEDIT_WRITE_EXPECTED = f"{_TEXTEDIT_WRITE_LINE1}\n{_TEXTEDIT_WRITE_LINE2}\n"

_TEXTEDIT_ORIGINAL = (
    "The morning sky held a pale colour over the harbour.\n"
    "Every house along the lane showed a bright colour on its door.\n"
    "A painter mixed each colour by hand until the colour matched the tile.\n"
    "By noon the warm colour faded into a softer colour near the water.\n"
    "Only one flag kept its original colour through the afternoon.\n"
)
_TEXTEDIT_EXPECTED = _TEXTEDIT_ORIGINAL.replace("colour", "color")

_LETTER_TITLE = "Quarterly Operations Update"
_LETTER_BODY = (
    "All regional depots completed the autumn equipment inspection ahead of schedule.",
    "Please send any remaining maintenance requests before Friday afternoon.",
)
_LETTER_RTF = build_rtf((_LETTER_TITLE, *_LETTER_BODY))

_MEMO_PARAGRAPHS = (
    "First paragraph: server maintenance begins Saturday at 02:00 local time.",
    "Second paragraph: primary storage arrays will remain online during the check.",
    "Third paragraph: team leads should verify alert routing on Monday morning.",
    "Fourth paragraph: contact the on-call desk with any follow-up questions.",
)
_MEMO_RTF = build_rtf(_MEMO_PARAGRAPHS)

_PAGES_OLD_TITLE = "Draft Operations Report"
_PAGES_NEW_TITLE = "Annual Operations Summary 2026"
_PAGES_BODY = (
    "Field teams maintained a ninety-nine percent on-time dispatch rate across all routes.",
    "Inventory audits confirmed balanced spare-parts stock at every depot.",
)
_PAGES_DOCX = build_minimal_docx((_PAGES_OLD_TITLE, *_PAGES_BODY))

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

_LEDGER_HEADER = ("Entry", "Category", "Amount")
_LEDGER_ROWS: tuple[tuple[str, str, str], ...] = (
    ("E01", "Hardware", "415.00"),
    ("E02", "Travel", "89.50"),
    ("E03", "Supplies", "34.25"),
    ("E04", "Software", "1240.00"),
    ("E05", "Shipping", "18.75"),
    ("E06", "Equipment", "675.40"),
    ("E07", "Meals", "52.10"),
    ("E08", "Hosting", "310.00"),
    ("E09", "Training", "890.00"),
    ("E10", "Repairs", "145.60"),
    ("E11", "Printing", "67.80"),
    ("E12", "Utilities", "230.90"),
)
_LEDGER_SORTED_ROWS: tuple[tuple[str, str, str], ...] = tuple(
    sorted(_LEDGER_ROWS, key=lambda row: Decimal(row[2]))
)
_LEDGER_CSV = (
    ",".join(_LEDGER_HEADER)
    + "\n"
    + "\n".join(",".join(row) for row in _LEDGER_ROWS)
    + "\n"
).encode("utf-8")

_WEEKS_INPUT_HEADER = ("Week", "Revenue", "Cost")
_WEEKS_OUTPUT_HEADER = ("Week", "Revenue", "Cost", "Profit")
_WEEKS_ROWS: tuple[tuple[str, str, str], ...] = (
    ("Week 1", "1250.00", "820.50"),
    ("Week 2", "1410.75", "905.25"),
    ("Week 3", "980.00", "640.00"),
    ("Week 4", "1630.50", "1120.00"),
    ("Week 5", "1195.25", "780.75"),
    ("Week 6", "1540.00", "990.50"),
)
_WEEKS_CSV = (
    ",".join(_WEEKS_INPUT_HEADER)
    + "\n"
    + "\n".join(",".join(row) for row in _WEEKS_ROWS)
    + "\n"
).encode("utf-8")

_PREVIEW_PHOTO_PNG = build_marker_png(400, 200, marker_size=40)

# Unambiguous lowercase ASCII filenames starting with distinct letters (review m9).
_INBOX_FILES: dict[str, bytes] = {
    "sierra.log": b"log entry\n",
    "alpha.txt": b"alpha notes\n",
    "november.md": b"# november\n",
    "delta.pdf": build_minimal_pdf("Delta"),
    "hotel.txt": b"hotel booking\n",
    "echo.csv": b"k,v\n1,2\n",
}
_INBOX_SORTED_NAMES = tuple(sorted(_INBOX_FILES))


# --- Dynamic task preparers (per-run tokens & computed dates per m8/m9) ---


def _prepare_web_flight_form(now: datetime) -> PreparedTaskFixtures:
    flight_date = next_month_10th(now.date())
    iso = flight_date.isoformat()
    return PreparedTaskFixtures(
        prompt_vars={"flight_date": iso, "flight_date_human": _human_date(flight_date)},
        state={"flight_date": iso},
    )


def _prepare_web_sort_results(now: datetime) -> PreparedTaskFixtures:
    pickup = now.date() + timedelta(days=14)
    dropoff = pickup + timedelta(days=3)
    return PreparedTaskFixtures(
        prompt_vars={
            "pickup_date": pickup.isoformat(),
            "dropoff_date": dropoff.isoformat(),
        },
        state={
            "pickup_date": pickup.isoformat(),
            "dropoff_date": dropoff.isoformat(),
        },
    )


def _prepare_web_table_answer(_now: datetime) -> PreparedTaskFixtures:
    winning_sku = f"SKU-{secrets.token_hex(3).upper()}"
    seed = secrets.token_hex(6)
    return PreparedTaskFixtures(
        web_pages=build_price_table_pages(winning_sku, seed=seed),
        state={"winning_sku": winning_sku},
    )


def _prepare_web_save_pdf(_now: datetime) -> PreparedTaskFixtures:
    marker = f"ARTICLE-{secrets.token_hex(4).upper()}"
    return PreparedTaskFixtures(
        web_pages=build_article_pages(marker),
        state={"marker": marker},
    )


def _prepare_calendar_create_event(now: datetime) -> PreparedTaskFixtures:
    event_date = next_wednesday(now.date())
    token = secrets.token_hex(3)
    summary = f"Design review {token}"
    return PreparedTaskFixtures(
        prompt_vars={
            "calendar_name": EVAL_CALENDAR_NAME,
            "event_summary": summary,
            "event_date": event_date.isoformat(),
            "event_date_human": _human_date(event_date),
        },
        state={
            "event_summary": summary,
            "event_date": event_date,
        },
    )


def _prepare_calendar_reschedule(now: datetime) -> PreparedTaskFixtures:
    event_date = next_wednesday(now.date()) + timedelta(days=1)
    uid = f"zeta-eval-standup-{secrets.token_hex(4)}@zeta.local"
    ics_bytes = build_standup_ics(
        uid=uid,
        event_date=event_date,
        start_hhmm="0900",
        end_hhmm="0930",
        summary="Team Standup",
    )
    return PreparedTaskFixtures(
        files={"standup.ics": ics_bytes},
        prompt_vars={
            "calendar_name": EVAL_CALENDAR_NAME,
            "event_date": event_date.isoformat(),
            "event_date_human": _human_date(event_date),
        },
        state={
            "uid": uid,
            "event_date": event_date,
        },
    )


def _prepare_cross_web_to_note(_now: datetime) -> PreparedTaskFixtures:
    order_id = f"ORD-{secrets.randbelow(900_000) + 100_000}"
    order_total = "$142.85"
    return PreparedTaskFixtures(
        web_pages=build_receipt_pages(order_id, order_total),
        state={"order_id": order_id, "order_total": order_total},
    )


# --- Task check adapters ---


def _check_web_shop_filter(ctx: TaskContext) -> str | None:
    if ctx.web is None:
        return "web fixture was not started"
    return check_web_shop_filter(ctx.web.requests, expected_item_id=SHOP_EXPECTED_ITEM_ID)


def _check_web_flight_form(ctx: TaskContext) -> str | None:
    if ctx.web is None:
        return "web fixture was not started"
    return check_web_flight_form(
        ctx.web.requests,
        expected_from="DUB",
        expected_to="VIE",
        expected_trip="oneway",
        expected_date=str(ctx.state["flight_date"]),
        expected_adults="2",
    )


def _check_web_forum_nav(ctx: TaskContext) -> str | None:
    if ctx.web is None:
        return "web fixture was not started"
    return check_web_forum_nav(
        ctx.web.requests,
        expected_category="general",
        expected_topic_id=FORUM_EXPECTED_TOPIC_ID,
    )


def _check_web_sort_results(ctx: TaskContext) -> str | None:
    if ctx.web is None:
        return "web fixture was not started"
    return check_web_sort_results(
        ctx.web.requests,
        expected_city="zurich",
        expected_size="large",
        expected_pickup=str(ctx.state["pickup_date"]),
        expected_dropoff=str(ctx.state["dropoff_date"]),
        expected_sort="price_asc",
    )


def _check_web_table_answer(ctx: TaskContext) -> str | None:
    return check_web_table_answer(
        ctx.stream.final_message,
        expected_sku=str(ctx.state["winning_sku"]),
    )


def _check_web_save_pdf(ctx: TaskContext) -> str | None:
    return check_pdf_file(ctx.fixture_dir, filename="page.pdf")


def _check_web_live_fact(ctx: TaskContext) -> str | None:
    return check_answer_regex(ctx.stream.final_message, pattern=r"\b1889\b")


def _check_finder_rename(ctx: TaskContext) -> str | None:
    return check_finder_rename(
        ctx.fixture_dir,
        old_name="todo_list_Jan_1",
        new_name="todo_list_Jan_2",
        expected_files=_FINDER_RENAME_FILES,
    )


def _check_finder_sort_by_type(ctx: TaskContext) -> str | None:
    return check_finder_sort_by_type(
        ctx.fixture_dir,
        expected_folders={"Images": _FINDER_SORT_IMAGES, "Docs": _FINDER_SORT_DOCS},
    )


def _check_finder_compress(ctx: TaskContext) -> str | None:
    return check_finder_compress(
        ctx.fixture_dir,
        archive_name="report.zip",
        folder_name="report",
        expected_files=_FINDER_COMPRESS_FILES,
    )


def _check_finder_copy_to_dirs(ctx: TaskContext) -> str | None:
    return check_finder_copy_to_dirs(
        ctx.fixture_dir,
        filename="file1.txt",
        target_dirs=_FINDER_COPY_DIRS,
        expected_bytes=_FINDER_COPY_BYTES,
    )


def _check_finder_tag_red(ctx: TaskContext) -> str | None:
    return check_finder_tag_red(
        ctx.fixture_dir,
        tagged_files=_FINDER_TAG_PDFS,
        untagged_files=_FINDER_TAG_OTHERS,
        tag="Red",
    )


def _check_textedit_write(ctx: TaskContext) -> str | None:
    return check_textedit_write(
        ctx.fixture_dir,
        filename="note.txt",
        expected_text=_TEXTEDIT_WRITE_EXPECTED,
    )


def _check_textedit_replace_all(ctx: TaskContext) -> str | None:
    return check_textedit_replace_all(
        ctx.fixture_dir,
        filename="essay.txt",
        expected_text=_TEXTEDIT_EXPECTED,
    )


def _check_textedit_center_bold(ctx: TaskContext) -> str | None:
    return check_textedit_center_bold(
        ctx.fixture_dir,
        filename="letter.rtf",
        expected_title=_LETTER_TITLE,
        expected_body_paragraphs=_LETTER_BODY,
    )


def _check_textedit_double_space(ctx: TaskContext) -> str | None:
    return check_textedit_double_space(
        ctx.fixture_dir,
        filename="memo.rtf",
        expected_paragraphs=_MEMO_PARAGRAPHS,
        double_spaced_count=2,
    )


def _check_pages_edit_export_docx(ctx: TaskContext) -> str | None:
    return check_pages_edit_export_docx(
        ctx.fixture_dir,
        filename="report-out.docx",
        expected_title=_PAGES_NEW_TITLE,
        expected_body_paragraphs=_PAGES_BODY,
    )


def _check_pages_export_pdf(ctx: TaskContext) -> str | None:
    return check_pdf_file(ctx.fixture_dir, filename="report.pdf")


def _check_numbers_total_row(ctx: TaskContext) -> str | None:
    return check_numbers_total_row(
        ctx.fixture_dir,
        output_filename="out.csv",
        expected_header=_SALES_HEADER,
        expected_rows=_SALES_ROWS,
    )


def _check_numbers_sort(ctx: TaskContext) -> str | None:
    return check_numbers_sort(
        ctx.fixture_dir,
        output_filename="out.csv",
        expected_header=_LEDGER_HEADER,
        expected_rows=_LEDGER_SORTED_ROWS,
    )


def _check_numbers_profit_column(ctx: TaskContext) -> str | None:
    return check_numbers_profit_column(
        ctx.fixture_dir,
        output_filename="out.csv",
        expected_header=_WEEKS_OUTPUT_HEADER,
        expected_rows=_WEEKS_ROWS,
    )


def _check_preview_rotate(ctx: TaskContext) -> str | None:
    return check_preview_rotate(ctx.fixture_dir, filename="photo.png")


def _check_calendar_create_event(ctx: TaskContext) -> str | None:
    return check_calendar_create_event(
        ctx.fixture_dir,
        filename="zeta-eval.ics",
        expected_summary=str(ctx.state["event_summary"]),
        expected_date=ctx.state["event_date"],
        expected_start_hm=(14, 0),
        expected_end_hm=(15, 0),
    )


def _check_calendar_reschedule(ctx: TaskContext) -> str | None:
    return check_calendar_reschedule(
        ctx.fixture_dir,
        filename="zeta-eval.ics",
        expected_uid=str(ctx.state["uid"]),
        expected_date=ctx.state["event_date"],
        expected_start_hm=(10, 30),
        expected_duration_minutes=30,
    )


def _check_cross_web_to_note(ctx: TaskContext) -> str | None:
    return check_cross_web_to_note(
        ctx.fixture_dir,
        filename="summary.txt",
        expected_order_id=str(ctx.state["order_id"]),
        expected_order_total=str(ctx.state["order_total"]),
    )


def _check_cross_folder_index(ctx: TaskContext) -> str | None:
    return check_cross_folder_index(
        ctx.fixture_dir,
        filename="index.txt",
        expected_names=_INBOX_SORTED_NAMES,
    )


# --- Approved v1 task catalog (26 tasks; Mail and System Settings excluded) ---

TASKS: tuple[Task, ...] = (
    # --- 1. Web (Safari, 7) ---
    Task(
        id="web-shop-filter",
        category="web",
        apps=(SAFARI_BUNDLE_ID,),
        prompt_template=(
            "In Safari, the local shop is open at `{url}`. "
            "Search for `drip coffee maker`, filter to On sale only, price between 25 and 60, "
            "and color Black. Apply the filters, then open the first matching product."
        ),
        launches=(LaunchSpec(SAFARI_BUNDLE_ID, "$URL"),),
        web_pages=build_shop_pages(),
        check=_check_web_shop_filter,
        osworld_analog="7f52cab9",
    ),
    Task(
        id="web-flight-form",
        category="web",
        apps=(SAFARI_BUNDLE_ID,),
        prompt_template=(
            "In Safari, the local flight booking page is open at `{url}`. "
            "Search for a one-way flight from Dublin (DUB) to Vienna (VIE) departing on "
            "{flight_date_human} (`{flight_date}`) for 2 adults, and submit the form once."
        ),
        launches=(LaunchSpec(SAFARI_BUNDLE_ID, "$URL"),),
        web_pages=build_flight_pages(),
        prepare=_prepare_web_flight_form,
        check=_check_web_flight_form,
        osworld_analog="f79439ad",
    ),
    Task(
        id="web-forum-nav",
        category="web",
        apps=(SAFARI_BUNDLE_ID,),
        prompt_template=(
            "In Safari, the local forum is open at `{url}`. "
            "Open the `General` category, then open the topic with the most replies."
        ),
        launches=(LaunchSpec(SAFARI_BUNDLE_ID, "$URL"),),
        web_pages=build_forum_pages(),
        check=_check_web_forum_nav,
        osworld_analog="a96b564e",
    ),
    Task(
        id="web-sort-results",
        category="web",
        apps=(SAFARI_BUNDLE_ID,),
        prompt_template=(
            "In Safari, the local car rental page is open at `{url}`. "
            "Search for a Large car in Zurich with pick-up date `{pickup_date}` and "
            "drop-off date `{dropoff_date}`, sorted by Price: Low to High, and update the results."
        ),
        launches=(LaunchSpec(SAFARI_BUNDLE_ID, "$URL"),),
        web_pages=build_rental_pages(),
        prepare=_prepare_web_sort_results,
        check=_check_web_sort_results,
        osworld_analog="1704f00f",
    ),
    Task(
        id="web-table-answer",
        category="web",
        apps=(SAFARI_BUNDLE_ID,),
        prompt_template=(
            "In Safari, a 40-row price table is open at `{url}`. "
            "Find the SKU with the lowest unit price and reply with that single SKU only."
        ),
        launches=(LaunchSpec(SAFARI_BUNDLE_ID, "$URL"),),
        prepare=_prepare_web_table_answer,
        check=_check_web_table_answer,
    ),
    Task(
        id="web-save-pdf",
        category="web",
        apps=(SAFARI_BUNDLE_ID,),
        prompt_template=(
            "In Safari, a local article page is open at `{url}`. "
            "Export the open page as a PDF named `page.pdf` inside `{fixture_dir}` "
            "(using File > Export as PDF)."
        ),
        launches=(LaunchSpec(SAFARI_BUNDLE_ID, "$URL"),),
        prepare=_prepare_web_save_pdf,
        check=_check_web_save_pdf,
        panel=True,
        osworld_analog="e1e75309",
    ),
    Task(
        id="web-live-fact",
        category="web",
        apps=(SAFARI_BUNDLE_ID,),
        prompt_template=(
            "In Safari, using `https://en.wikipedia.org`, find the year the Eiffel Tower "
            "opened to the public. Reply with the four-digit year only."
        ),
        launches=(LaunchSpec(SAFARI_BUNDLE_ID, "https://en.wikipedia.org"),),
        check=_check_web_live_fact,
        require_target_app=SAFARI_BUNDLE_ID,
    ),
    # --- 2. Finder (5) ---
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
        check=_check_finder_rename,
        osworld_analog="e0df059f",
    ),
    Task(
        id="finder-sort-by-type",
        category="finder",
        apps=(FINDER_BUNDLE_ID,),
        prompt_template=(
            "In Finder, inside `{fixture_dir}`, create two folders named `Images` and `Docs`. "
            "Move every `.jpg` and `.png` file into `Images`, and move every `.pdf` and `.txt` "
            "file into `Docs`. Leave no files at the top level of `{fixture_dir}`."
        ),
        launches=(LaunchSpec(FINDER_BUNDLE_ID, "."),),
        files=_FINDER_SORT_ALL_FILES,
        check=_check_finder_sort_by_type,
        osworld_analog="23393935",
    ),
    Task(
        id="finder-compress",
        category="finder",
        apps=(FINDER_BUNDLE_ID,),
        prompt_template=(
            "In Finder, inside `{fixture_dir}`, compress the folder `report` "
            "(for example via right-click > Compress) so that `{fixture_dir}/report.zip` is created."
        ),
        launches=(LaunchSpec(FINDER_BUNDLE_ID, "."),),
        dirs=("report",),
        files={
            f"report/{name}": content for name, content in _FINDER_COMPRESS_FILES.items()
        },
        check=_check_finder_compress,
        osworld_analog="37887e8c",
    ),
    Task(
        id="finder-copy-to-dirs",
        category="finder",
        apps=(FINDER_BUNDLE_ID,),
        prompt_template=(
            "In Finder, inside `{fixture_dir}`, copy `file1.txt` into each of `dir1`, `dir2`, "
            "and `dir3`. Keep the original `file1.txt` in `{fixture_dir}` unchanged."
        ),
        launches=(LaunchSpec(FINDER_BUNDLE_ID, "."),),
        dirs=_FINDER_COPY_DIRS,
        files={"file1.txt": _FINDER_COPY_BYTES},
        check=_check_finder_copy_to_dirs,
        osworld_analog="6f56bf42",
    ),
    Task(
        id="finder-tag-red",
        category="finder",
        apps=(FINDER_BUNDLE_ID,),
        prompt_template=(
            "In Finder, inside `{fixture_dir}`, apply the `Red` Finder tag to every `.pdf` file. "
            "Do not apply the `Red` tag to any non-PDF file."
        ),
        launches=(LaunchSpec(FINDER_BUNDLE_ID, "."),),
        files=_FINDER_TAG_FILES,
        check=_check_finder_tag_red,
    ),
    # --- 3. TextEdit (4) ---
    Task(
        id="textedit-write",
        category="textedit",
        apps=(TEXTEDIT_BUNDLE_ID,),
        prompt_template=(
            "In TextEdit, the blank file `note.txt` from `{fixture_dir}` is open. "
            "Write exactly these two lines and save the file:\n"
            f"{_TEXTEDIT_WRITE_LINE1}\n"
            f"{_TEXTEDIT_WRITE_LINE2}"
        ),
        launches=(LaunchSpec(TEXTEDIT_BUNDLE_ID, "note.txt"),),
        files={"note.txt": b""},
        check=_check_textedit_write,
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
        check=_check_textedit_replace_all,
        osworld_analog="d53ff5ee",
    ),
    Task(
        id="textedit-center-bold",
        category="textedit",
        apps=(TEXTEDIT_BUNDLE_ID,),
        prompt_template=(
            "In TextEdit, `letter.rtf` from `{fixture_dir}` is open. "
            "Make the first line (the title) both bold and centered, leave the body paragraphs "
            "unchanged, and save the file."
        ),
        launches=(LaunchSpec(TEXTEDIT_BUNDLE_ID, "letter.rtf"),),
        files={"letter.rtf": _LETTER_RTF},
        check=_check_textedit_center_bold,
        osworld_analog="3ef2b351",
    ),
    Task(
        id="textedit-double-space",
        category="textedit",
        apps=(TEXTEDIT_BUNDLE_ID,),
        prompt_template=(
            "In TextEdit, `memo.rtf` from `{fixture_dir}` is open. "
            "Set double line spacing (2.0) on the first two paragraphs only, "
            "leaving paragraphs 3 and 4 unchanged, and save the file."
        ),
        launches=(LaunchSpec(TEXTEDIT_BUNDLE_ID, "memo.rtf"),),
        files={"memo.rtf": _MEMO_RTF},
        check=_check_textedit_double_space,
        osworld_analog="0810415c",
    ),
    # --- 4. Pages (2) ---
    Task(
        id="pages-edit-export-docx",
        category="pages",
        apps=(PAGES_BUNDLE_ID,),
        prompt_template=(
            "In Pages, `report.docx` from `{fixture_dir}` is open. "
            f"Change the title (first paragraph) to `{_PAGES_NEW_TITLE}`, keep the body "
            "paragraphs unchanged, and export as Word to `{fixture_dir}/report-out.docx`."
        ),
        launches=(LaunchSpec(PAGES_BUNDLE_ID, "report.docx"),),
        files={"report.docx": _PAGES_DOCX},
        check=_check_pages_edit_export_docx,
        panel=True,
        osworld_analog="adf5e2c3",
    ),
    Task(
        id="pages-export-pdf",
        category="pages",
        apps=(PAGES_BUNDLE_ID,),
        prompt_template=(
            "In Pages, `report.docx` from `{fixture_dir}` is open. "
            "Export the document as PDF to `{fixture_dir}/report.pdf`."
        ),
        launches=(LaunchSpec(PAGES_BUNDLE_ID, "report.docx"),),
        files={"report.docx": _PAGES_DOCX},
        check=_check_pages_export_pdf,
        panel=True,
        osworld_analog="4bcb1253",
    ),
    # --- 5. Numbers (3) ---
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
        check=_check_numbers_total_row,
        panel=True,
        osworld_analog="0326d92d",
    ),
    Task(
        id="numbers-sort",
        category="numbers",
        apps=(NUMBERS_BUNDLE_ID,),
        prompt_template=(
            "In Numbers, `ledger.csv` from `{fixture_dir}` is open. "
            "Sort the table rows by the `Amount` column in ascending order (smallest to largest), "
            "keeping the header row unchanged, and export the table as CSV to `{fixture_dir}/out.csv`."
        ),
        launches=(LaunchSpec(NUMBERS_BUNDLE_ID, "ledger.csv"),),
        files={"ledger.csv": _LEDGER_CSV},
        check=_check_numbers_sort,
        panel=True,
        osworld_analog="51b11269",
    ),
    Task(
        id="numbers-profit-column",
        category="numbers",
        apps=(NUMBERS_BUNDLE_ID,),
        prompt_template=(
            "In Numbers, `weeks.csv` from `{fixture_dir}` is open. "
            "Add a new column titled `Profit` immediately to the right of `Cost` where each row's "
            "value equals `Revenue - Cost`. Keep all existing columns and rows unchanged, and "
            "export the table as CSV to `{fixture_dir}/out.csv`."
        ),
        launches=(LaunchSpec(NUMBERS_BUNDLE_ID, "weeks.csv"),),
        files={"weeks.csv": _WEEKS_CSV},
        check=_check_numbers_profit_column,
        panel=True,
        osworld_analog="1e8df695",
    ),
    # --- 6. Preview (1) ---
    Task(
        id="preview-rotate",
        category="preview",
        apps=(PREVIEW_BUNDLE_ID,),
        prompt_template=(
            "In Preview, `photo.png` from `{fixture_dir}` is open. "
            "Rotate the image 90 degrees clockwise (Tools > Rotate Right) and save the file."
        ),
        launches=(LaunchSpec(PREVIEW_BUNDLE_ID, "photo.png"),),
        files={"photo.png": _PREVIEW_PHOTO_PNG},
        check=_check_preview_rotate,
    ),
    # --- 7. Calendar (2; local "On My Mac" zeta-eval only) ---
    Task(
        id="calendar-create-event",
        category="calendar",
        apps=(CALENDAR_BUNDLE_ID,),
        prompt_template=(
            "In Calendar, using only the local `{calendar_name}` calendar under `On My Mac`, "
            "create an event titled `{event_summary}` on Wednesday, {event_date_human} "
            "(`{event_date}`) from 14:00 to 15:00 local time. "
            "Then export the `{calendar_name}` calendar to `{fixture_dir}/zeta-eval.ics`. "
            "Never create or edit events in any synced account calendar."
        ),
        launches=(LaunchSpec(CALENDAR_BUNDLE_ID, None),),
        prepare=_prepare_calendar_create_event,
        check=_check_calendar_create_event,
        panel=True,
        osworld_analog="3a93cae4",
        requires_calendar=True,
    ),
    Task(
        id="calendar-reschedule",
        category="calendar",
        apps=(CALENDAR_BUNDLE_ID,),
        prompt_template=(
            "In Calendar, import `{fixture_dir}/standup.ics` into the local `{calendar_name}` "
            "calendar under `On My Mac`. Move the imported `Team Standup` event on "
            "{event_date_human} (`{event_date}`) to start at 10:30 local time (keeping the same "
            "date and 30-minute duration, 10:30–11:00). "
            "Then export `{calendar_name}` to `{fixture_dir}/zeta-eval.ics`. "
            "Never write to any synced account calendar."
        ),
        launches=(LaunchSpec(CALENDAR_BUNDLE_ID, None),),
        prepare=_prepare_calendar_reschedule,
        check=_check_calendar_reschedule,
        panel=True,
        requires_calendar=True,
    ),
    # --- 8. Cross-app (2) ---
    Task(
        id="cross-web-to-note",
        category="cross_app",
        apps=(SAFARI_BUNDLE_ID, TEXTEDIT_BUNDLE_ID),
        prompt_template=(
            "In Safari, an order receipt page is open at `{url}`. "
            "Read the Order ID and Order Total from the receipt, then write a single line "
            "`<order_id>: <order_total>` into `summary.txt` (open in TextEdit from "
            "`{fixture_dir}`) and save the file."
        ),
        launches=(
            LaunchSpec(SAFARI_BUNDLE_ID, "$URL"),
            LaunchSpec(TEXTEDIT_BUNDLE_ID, "summary.txt"),
        ),
        files={"summary.txt": b""},
        prepare=_prepare_cross_web_to_note,
        check=_check_cross_web_to_note,
        osworld_analog="f8cfa149",
    ),
    Task(
        id="cross-folder-index",
        category="cross_app",
        apps=(FINDER_BUNDLE_ID, TEXTEDIT_BUNDLE_ID),
        prompt_template=(
            "In Finder, `{fixture_dir}/inbox` is open, and in TextEdit `{fixture_dir}/index.txt` "
            "is open. Write the names of all files inside `{fixture_dir}/inbox` into `index.txt`, "
            "sorted in ascending alphabetical (ASCII codepoint) order, one filename per line, "
            "and save the file."
        ),
        launches=(
            LaunchSpec(FINDER_BUNDLE_ID, "inbox"),
            LaunchSpec(TEXTEDIT_BUNDLE_ID, "index.txt"),
        ),
        dirs=("inbox",),
        files={
            "index.txt": b"",
            **{f"inbox/{name}": content for name, content in _INBOX_FILES.items()},
        },
        check=_check_cross_folder_index,
        osworld_analog="81c425f5",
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

"""Deterministic, fixture-only pass checks for the macOS computer-use suite."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import plistlib
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from evals._headless import ParsedHeadlessStream
    from evals.computer_macos.web import RequestRecord

USER_TAGS_XATTR = "com.apple.metadata:_kMDItemUserTags"
_SKU_TOKEN_RE = re.compile(r"\bSKU-[A-Z0-9]{6}\b")
_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_ICS_DT_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})(Z?)$")
_ICS_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)
_SYNCED_PROP_PREFIXES = (
    "X-GOOGLE-",
    "X-ICLOUD-",
    "X-EXCHANGE-",
    "X-MICROSOFT-",
)
_SYNCED_VALUE_MARKERS = (
    "icloud.com",
    "google.com",
    "gmail.com",
    "caldav",
    "exchange",
    "outlook.com",
    "office365",
    "yahoo.com",
    "fastmail",
    "http://",
    "https://",
)
_RTF_SKIP_DESTINATIONS = frozenset(
    {
        "fonttbl",
        "colortbl",
        "expandedcolortbl",
        "stylesheet",
        "info",
        "listtable",
        "listoverridetable",
        "pict",
        "header",
        "footer",
        "headerl",
        "headerr",
        "headerf",
        "footerl",
        "footerr",
        "footerf",
        "filetbl",
        "revtbl",
        "rsidtbl",
        "generator",
    }
)


def _is_plain_file(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()


def _is_plain_dir(path: Path) -> bool:
    return not path.is_symlink() and path.is_dir()


def _parse_decimal(cell: str) -> Decimal | None:
    cleaned = cell.strip()
    if not cleaned:
        return None
    if cleaned.startswith("$"):
        cleaned = cleaned[1:].strip()
    cleaned = cleaned.replace(",", "")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    return value.quantize(Decimal("0.01"))


def _first_val(mapping: Mapping[str, Sequence[str]], key: str) -> str:
    values = mapping.get(key)
    return values[0].strip() if values else ""


# --- Target app requirement (m8) ---


def check_required_target_app(
    required_bundle_id: str,
    stream: ParsedHeadlessStream,
) -> str | None:
    """Require at least one ``computer`` call while ``required_bundle_id`` was targeted."""
    if required_bundle_id.strip().lower() not in stream.computer_call_targets:
        return f"no computer call while {required_bundle_id} was targeted"
    return None


# --- Web checks ---


def check_web_shop_filter(
    requests: Sequence[RequestRecord],
    *,
    expected_item_id: str,
    expected_query: str = "drip coffee maker",
    expected_min_price: Decimal = Decimal("25.00"),
    expected_max_price: Decimal = Decimal("60.00"),
    expected_color: str = "black",
) -> str | None:
    """Verify shop search had all 4 filters and last product page opened the expected item."""
    product_indices = [
        idx
        for idx, req in enumerate(requests)
        if req.method == "GET" and req.status == 200 and req.path == "/product"
    ]
    if not product_indices:
        return "no product page was opened"
    last_product_idx = product_indices[-1]
    actual_id = _first_val(requests[last_product_idx].query, "id")
    if actual_id != expected_item_id:
        return f"last product id expected {expected_item_id!r}, got {actual_id!r}"

    search_reqs = [
        req
        for req in requests[:last_product_idx]
        if req.method == "GET" and req.status == 200 and req.path == "/search"
    ]
    if not search_reqs:
        return "no filtered /search request preceded product open"
    last_search = search_reqs[-1]
    actual_q = " ".join(_first_val(last_search.query, "q").lower().split())
    if actual_q != expected_query.lower():
        return f"search query expected {expected_query!r}, got {actual_q!r}"
    if _first_val(last_search.query, "sale").lower() not in ("1", "on", "true"):
        return "on-sale filter was not enabled"
    min_p = _parse_decimal(_first_val(last_search.query, "min_price"))
    max_p = _parse_decimal(_first_val(last_search.query, "max_price"))
    if min_p != expected_min_price or max_p != expected_max_price:
        return (
            f"price filter expected {expected_min_price}-{expected_max_price}, "
            f"got {min_p}-{max_p}"
        )
    actual_color = _first_val(last_search.query, "color").lower()
    if actual_color != expected_color.lower():
        return f"color filter expected {expected_color!r}, got {actual_color!r}"
    return None


def check_web_flight_form(
    requests: Sequence[RequestRecord],
    *,
    expected_from: str,
    expected_to: str,
    expected_trip: str,
    expected_date: str,
    expected_adults: str,
) -> str | None:
    """Verify exactly one flight-booking POST with all expected fields."""
    posts = [
        req
        for req in requests
        if req.method == "POST" and req.status == 200 and req.path == "/book"
    ]
    if len(posts) != 1:
        return f"expected exactly 1 booking POST, got {len(posts)}"
    fields = posts[0].fields
    expected = {
        "from": expected_from,
        "to": expected_to,
        "trip": expected_trip,
        "date": expected_date,
        "adults": expected_adults,
    }
    for key, expected_val in expected.items():
        actual_val = _first_val(fields, key)
        if actual_val != expected_val:
            return f"POST field {key!r} expected {expected_val!r}, got {actual_val!r}"
    return None


def check_web_forum_nav(
    requests: Sequence[RequestRecord],
    *,
    expected_category: str,
    expected_topic_id: str,
) -> str | None:
    """Verify category visited and last GET opened the highest-reply topic."""
    ok_gets = [req for req in requests if req.method == "GET" and req.status == 200]
    if not ok_gets:
        return "no forum GET requests recorded"
    visited_cat = any(
        req.path == "/category" and _first_val(req.query, "name").lower() == expected_category.lower()
        for req in ok_gets
    )
    if not visited_cat:
        return f"category {expected_category!r} was not visited"
    last_get = ok_gets[-1]
    if last_get.path != "/topic":
        return f"last GET was {last_get.path!r}, expected '/topic'"
    actual_topic = _first_val(last_get.query, "id")
    if actual_topic != expected_topic_id:
        return f"last topic expected {expected_topic_id!r}, got {actual_topic!r}"
    return None


def check_web_sort_results(
    requests: Sequence[RequestRecord],
    *,
    expected_city: str,
    expected_size: str,
    expected_pickup: str,
    expected_dropoff: str,
    expected_sort: str = "price_asc",
) -> str | None:
    """Verify last rental results request matches city, size, dates, and sort order."""
    results_reqs = [
        req
        for req in requests
        if req.method == "GET" and req.status == 200 and req.path == "/results"
    ]
    if not results_reqs:
        return "no /results request recorded"
    last = results_reqs[-1]
    checks = (
        ("city", _first_val(last.query, "city").lower(), expected_city.lower()),
        ("size", _first_val(last.query, "size").lower(), expected_size.lower()),
        ("pickup", _first_val(last.query, "pickup"), expected_pickup),
        ("dropoff", _first_val(last.query, "dropoff"), expected_dropoff),
        ("sort", _first_val(last.query, "sort").lower(), expected_sort.lower()),
    )
    for key, actual, expected in checks:
        if actual != expected:
            return f"results param {key!r} expected {expected!r}, got {actual!r}"
    return None


def check_web_table_answer(
    final_message: str | None,
    *,
    expected_sku: str,
) -> str | None:
    """Require exactly one SKU-shaped token in ``final_message`` matching ``expected_sku`` (m8)."""
    if not final_message:
        return "missing final assistant answer"
    matches = _SKU_TOKEN_RE.findall(final_message.upper())
    if len(matches) != 1:
        return f"expected exactly 1 SKU token in answer, found {len(matches)}"
    if matches[0] != expected_sku.upper():
        return f"answer SKU expected {expected_sku!r}, got {matches[0]!r}"
    return None


def check_pdf_file(
    fixture_dir: Path,
    *,
    filename: str,
    min_bytes: int = 1025,
) -> str | None:
    """Verify ``filename`` exists, starts with ``%PDF-``, and exceeds 1 KB."""
    target = fixture_dir / filename
    if not _is_plain_file(target):
        return f"missing PDF file: {filename}"
    raw = target.read_bytes()
    if not raw.startswith(b"%PDF-"):
        return f"file does not start with %PDF-: {filename}"
    if len(raw) < min_bytes:
        return f"PDF file too small ({len(raw)} bytes < {min_bytes}): {filename}"
    return None


def check_answer_regex(
    final_message: str | None,
    *,
    pattern: str,
) -> str | None:
    """Verify ``final_message`` matches ``pattern``."""
    if not final_message:
        return "missing final assistant answer"
    if re.search(pattern, final_message) is None:
        return f"final answer did not match {pattern!r}"
    return None


# --- Finder checks ---


def check_finder_rename(
    fixture_dir: Path,
    *,
    old_name: str,
    new_name: str,
    expected_files: Mapping[str, bytes],
) -> str | None:
    """Verify folder renamed from ``old_name`` to ``new_name`` with identical files."""
    old_path = fixture_dir / old_name
    new_path = fixture_dir / new_name
    if old_path.exists() or old_path.is_symlink():
        return f"old folder still exists: {old_name}"
    if not _is_plain_dir(new_path):
        return f"renamed folder missing: {new_name}"
    actual_names = sorted(
        entry.name for entry in new_path.iterdir() if entry.name != ".DS_Store"
    )
    expected_names = sorted(expected_files)
    if actual_names != expected_names:
        return f"folder entries differed: expected {expected_names}, got {actual_names}"
    for name, expected_bytes in expected_files.items():
        candidate = new_path / name
        if not _is_plain_file(candidate):
            return f"expected regular file: {new_name}/{name}"
        if candidate.read_bytes() != expected_bytes:
            return f"file contents changed: {new_name}/{name}"
    return None


def check_finder_sort_by_type(
    fixture_dir: Path,
    *,
    expected_folders: Mapping[str, Mapping[str, bytes]],
) -> str | None:
    """Verify files sorted into exact subfolders with unchanged sha256 and no top-level leftovers."""
    top_entries = sorted(
        entry.name for entry in fixture_dir.iterdir() if entry.name != ".DS_Store"
    )
    expected_top = sorted(expected_folders)
    if top_entries != expected_top:
        return f"top-level entries differed: expected {expected_top}, got {top_entries}"
    for folder_name, expected_files in expected_folders.items():
        folder_path = fixture_dir / folder_name
        if not _is_plain_dir(folder_path):
            return f"expected folder missing: {folder_name}"
        actual_names = sorted(
            entry.name for entry in folder_path.iterdir() if entry.name != ".DS_Store"
        )
        expected_names = sorted(expected_files)
        if actual_names != expected_names:
            return (
                f"folder {folder_name} entries differed: "
                f"expected {expected_names}, got {actual_names}"
            )
        for name, expected_bytes in expected_files.items():
            candidate = folder_path / name
            if not _is_plain_file(candidate):
                return f"expected regular file: {folder_name}/{name}"
            actual_sha = hashlib.sha256(candidate.read_bytes()).hexdigest()
            expected_sha = hashlib.sha256(expected_bytes).hexdigest()
            if actual_sha != expected_sha:
                return f"file contents changed (sha256 mismatch): {folder_name}/{name}"
    return None


def check_finder_compress(
    fixture_dir: Path,
    *,
    archive_name: str,
    folder_name: str,
    expected_files: Mapping[str, bytes],
) -> str | None:
    """Verify Finder-compressed zip archive has exact folder members and bytes."""
    archive_path = fixture_dir / archive_name
    if not _is_plain_file(archive_path):
        return f"missing archive: {archive_name}"
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            actual_members: dict[str, bytes] = {}
            for info in zf.infolist():
                name = info.filename
                if info.is_dir():
                    continue
                if name.startswith("__MACOSX/") or name.endswith("/.DS_Store") or name == ".DS_Store":
                    continue
                actual_members[name] = zf.read(info)
    except zipfile.BadZipFile:
        return f"invalid zip archive: {archive_name}"

    expected_members = {f"{folder_name}/{name}": data for name, data in expected_files.items()}
    if sorted(actual_members) != sorted(expected_members):
        return (
            f"zip members differed: expected {sorted(expected_members)}, "
            f"got {sorted(actual_members)}"
        )
    for member_name, expected_bytes in expected_members.items():
        if actual_members[member_name] != expected_bytes:
            return f"zip member bytes differed: {member_name}"
    return None


def check_finder_copy_to_dirs(
    fixture_dir: Path,
    *,
    filename: str,
    target_dirs: Sequence[str],
    expected_bytes: bytes,
) -> str | None:
    """Verify original file remains and each target dir contains an identical copy."""
    original = fixture_dir / filename
    if not _is_plain_file(original):
        return f"original file missing: {filename}"
    if original.read_bytes() != expected_bytes:
        return f"original file contents changed: {filename}"
    for dirname in target_dirs:
        dirpath = fixture_dir / dirname
        if not _is_plain_dir(dirpath):
            return f"target directory missing: {dirname}"
        entries = sorted(
            entry.name for entry in dirpath.iterdir() if entry.name != ".DS_Store"
        )
        if entries != [filename]:
            return f"directory {dirname} entries differed: expected [{filename!r}], got {entries}"
        copied = dirpath / filename
        if not _is_plain_file(copied):
            return f"expected regular file: {dirname}/{filename}"
        if copied.read_bytes() != expected_bytes:
            return f"copied file bytes differed: {dirname}/{filename}"
    return None


def read_file_xattr(path: Path, attr: str) -> bytes | None:
    """Read raw xattr bytes from a fixture file (uses ``/usr/bin/xattr`` on macOS)."""
    if sys.platform == "darwin":
        proc = subprocess.run(
            ["/usr/bin/xattr", "-px", attr, str(path)],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode != 0:
            return None
        hex_str = "".join(proc.stdout.split())
        if not hex_str:
            return None
        try:
            return bytes.fromhex(hex_str)
        except ValueError:
            return None
    getxattr = getattr(os, "getxattr", None)
    if getxattr is not None:
        try:
            return getxattr(path, attr)
        except OSError:
            return None
    return None


def parse_macos_tags_plist(raw: bytes | None) -> tuple[str, ...]:
    """Decode macOS ``_kMDItemUserTags`` binary/XML plist into normalized tag names."""
    if not raw:
        return ()
    try:
        loaded = plistlib.loads(raw)
    except Exception:  # noqa: BLE001
        return ()
    if not isinstance(loaded, list):
        return ()
    tags: list[str] = []
    for entry in loaded:
        if isinstance(entry, str):
            name = entry.split("\n", 1)[0].strip()
            if name:
                tags.append(name)
    return tuple(tags)


def check_finder_tag_red(
    fixture_dir: Path,
    *,
    tagged_files: Sequence[str],
    untagged_files: Sequence[str],
    tag: str = "Red",
    read_xattr: Callable[[Path, str], bytes | None] | None = None,
) -> str | None:
    """Verify ``tagged_files`` have ``tag`` in ``_kMDItemUserTags`` and ``untagged_files`` do not."""
    reader = read_xattr or read_file_xattr
    for name in tagged_files:
        target = fixture_dir / name
        if not _is_plain_file(target):
            return f"missing file: {name}"
        tags = parse_macos_tags_plist(reader(target, USER_TAGS_XATTR))
        if tag not in tags:
            return f"file {name} missing {tag!r} tag (got {list(tags)})"
    for name in untagged_files:
        target = fixture_dir / name
        if not _is_plain_file(target):
            return f"missing file: {name}"
        tags = parse_macos_tags_plist(reader(target, USER_TAGS_XATTR))
        if tag in tags:
            return f"file {name} unexpectedly has {tag!r} tag"
    return None


# --- TextEdit checks (plain text + RTF) ---


def check_textedit_write(
    fixture_dir: Path,
    *,
    filename: str,
    expected_text: str,
) -> str | None:
    """Verify ``filename`` equals ``expected_text`` with trailing newline normalized."""
    target = fixture_dir / filename
    if not _is_plain_file(target):
        return f"missing file: {filename}"
    try:
        actual = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"file is not valid UTF-8: {filename}"
    norm_actual = actual.replace("\r\n", "\n").rstrip("\n")
    norm_expected = expected_text.replace("\r\n", "\n").rstrip("\n")
    if norm_actual != norm_expected:
        return f"file text differed: {filename}"
    return None


def check_textedit_replace_all(
    fixture_dir: Path,
    *,
    filename: str,
    expected_text: str,
) -> str | None:
    """Verify ``filename`` matches ``expected_text`` with no other bytes changed."""
    target = fixture_dir / filename
    if not _is_plain_file(target):
        return f"missing file: {filename}"
    try:
        actual = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"file is not valid UTF-8: {filename}"
    if actual != expected_text:
        return f"file text differed: {filename}"
    return None


@dataclass(frozen=True, slots=True)
class RtfParagraph:
    """Parsed RTF paragraph with alignment, line-spacing, and bold-annotated runs."""

    runs: tuple[tuple[str, bool], ...]
    alignment: str
    sl: int | None
    slmult: int | None

    @property
    def text(self) -> str:
        return "".join(chunk for chunk, _bold in self.runs)


def parse_rtf_paragraphs(rtf_text: str) -> list[RtfParagraph]:
    """Parse RTF text into paragraphs preserving alignment, ``\\sl``/``\\slmult``, and bold runs."""
    paragraphs: list[RtfParagraph] = []
    runs: list[tuple[str, bool]] = []
    alignment = "left"
    sl: int | None = None
    slmult: int | None = None
    bold = False
    uc = 1
    skip_group = False
    stack: list[tuple[bool, int, bool]] = []

    def flush_paragraph() -> None:
        nonlocal runs
        paragraphs.append(
            RtfParagraph(runs=tuple(runs), alignment=alignment, sl=sl, slmult=slmult)
        )
        runs = []

    def append_text(text: str) -> None:
        if not skip_group and text:
            runs.append((text, bold))

    i = 0
    n = len(rtf_text)
    while i < n:
        ch = rtf_text[i]
        if ch == "{":
            stack.append((bold, uc, skip_group))
            i += 1
            continue
        if ch == "}":
            if stack:
                bold, uc, skip_group = stack.pop()
            i += 1
            continue
        if ch in ("\r", "\n"):
            i += 1
            continue
        if ch != "\\":
            append_text(ch)
            i += 1
            continue

        # Control symbol or control word after backslash.
        i += 1
        if i >= n:
            break
        nxt = rtf_text[i]
        if nxt in ("\\", "{", "}"):
            append_text(nxt)
            i += 1
            continue
        if nxt == "*":
            skip_group = True
            i += 1
            continue
        if nxt in ("\r", "\n"):
            # Backslash-newline is Cocoa TextEdit's paragraph break.
            if not skip_group:
                flush_paragraph()
            if nxt == "\r" and i + 1 < n and rtf_text[i + 1] == "\n":
                i += 2
            else:
                i += 1
            continue
        if nxt == "~":
            append_text("\u00a0")
            i += 1
            continue
        if nxt == "_":
            append_text("-")
            i += 1
            continue
        if nxt == "-":
            i += 1
            continue
        if nxt == "'" and i + 2 < n:
            hex_pair = rtf_text[i + 1 : i + 3]
            try:
                append_text(bytes.fromhex(hex_pair).decode("cp1252"))
            except ValueError:
                pass
            i += 3
            continue

        if nxt.isalpha():
            start = i
            while i < n and rtf_text[i].isalpha():
                i += 1
            word = rtf_text[start:i]
            sign = 1
            if i < n and rtf_text[i] == "-":
                sign = -1
                i += 1
            num_start = i
            while i < n and rtf_text[i].isdigit():
                i += 1
            param: int | None = int(rtf_text[num_start:i]) * sign if i > num_start else None
            if i < n and rtf_text[i] == " ":
                i += 1

            if word in _RTF_SKIP_DESTINATIONS:
                skip_group = True
                continue
            if skip_group:
                continue

            if word == "pard":
                alignment = "left"
                sl = None
                slmult = None
            elif word == "plain":
                bold = False
            elif word == "qc":
                alignment = "center"
            elif word == "ql":
                alignment = "left"
            elif word == "qr":
                alignment = "right"
            elif word == "qj":
                alignment = "justify"
            elif word == "b":
                bold = param != 0
            elif word == "sl":
                sl = param
            elif word == "slmult":
                slmult = param
            elif word == "par":
                flush_paragraph()
            elif word == "tab":
                append_text("\t")
            elif word == "uc" and param is not None and param >= 0:
                uc = param
            elif word == "u" and param is not None:
                codepoint = param if param >= 0 else param + 65536
                append_text(chr(codepoint))
                # Skip replacement characters following \uN.
                skipped = 0
                while skipped < uc and i < n and rtf_text[i] not in ("{", "}"):
                    if rtf_text[i] == "\\" and i + 3 < n and rtf_text[i + 1] == "'":
                        i += 4
                    else:
                        i += 1
                    skipped += 1
        else:
            i += 1

    if runs:
        flush_paragraph()
    return paragraphs


def _non_empty_rtf_paragraphs(rtf_text: str) -> list[RtfParagraph]:
    return [para for para in parse_rtf_paragraphs(rtf_text) if para.text.strip()]


def check_textedit_center_bold(
    fixture_dir: Path,
    *,
    filename: str,
    expected_title: str,
    expected_body_paragraphs: Sequence[str],
) -> str | None:
    """Verify RTF title paragraph is centered (``\\qc``) and bold, body unchanged."""
    target = fixture_dir / filename
    if not _is_plain_file(target):
        return f"missing RTF file: {filename}"
    try:
        raw = target.read_text(encoding="utf-8", errors="strict")
    except UnicodeDecodeError:
        raw = target.read_text(encoding="latin-1")
    if not raw.lstrip().startswith("{\\rtf"):
        return f"not a valid RTF file: {filename}"

    paras = _non_empty_rtf_paragraphs(raw)
    expected_total = 1 + len(expected_body_paragraphs)
    if len(paras) != expected_total:
        return f"expected {expected_total} paragraphs, got {len(paras)}"

    title = paras[0]
    if title.text.strip() != expected_title:
        return f"title text differed: expected {expected_title!r}, got {title.text.strip()!r}"
    if title.alignment != "center":
        return f"title paragraph is not centered (alignment={title.alignment!r})"
    non_bold = [
        ch for chunk, is_bold in title.runs for ch in chunk if not ch.isspace() and not is_bold
    ]
    if non_bold:
        return "title paragraph is not fully bold"

    for idx, expected_body in enumerate(expected_body_paragraphs, start=1):
        para = paras[idx]
        if para.text.strip() != expected_body:
            return f"body paragraph {idx} text differed"
        if para.alignment == "center":
            return f"body paragraph {idx} was unexpectedly centered"
        if any(not ch.isspace() and is_bold for chunk, is_bold in para.runs for ch in chunk):
            return f"body paragraph {idx} was unexpectedly bold"
    return None


def check_textedit_double_space(
    fixture_dir: Path,
    *,
    filename: str,
    expected_paragraphs: Sequence[str],
    double_spaced_count: int = 2,
) -> str | None:
    """Verify first ``double_spaced_count`` RTF paragraphs have 2.0x spacing and rest unchanged."""
    target = fixture_dir / filename
    if not _is_plain_file(target):
        return f"missing RTF file: {filename}"
    try:
        raw = target.read_text(encoding="utf-8", errors="strict")
    except UnicodeDecodeError:
        raw = target.read_text(encoding="latin-1")
    if not raw.lstrip().startswith("{\\rtf"):
        return f"not a valid RTF file: {filename}"

    paras = _non_empty_rtf_paragraphs(raw)
    if len(paras) != len(expected_paragraphs):
        return f"expected {len(expected_paragraphs)} paragraphs, got {len(paras)}"

    for idx, expected_text in enumerate(expected_paragraphs):
        para = paras[idx]
        if para.text.strip() != expected_text:
            return f"paragraph {idx + 1} text differed"
        is_double = para.slmult == 1 and para.sl is not None and 475 <= para.sl <= 485
        if idx < double_spaced_count:
            if not is_double:
                return (
                    f"paragraph {idx + 1} missing double line spacing "
                    f"(sl={para.sl}, slmult={para.slmult})"
                )
        elif para.slmult == 1 and para.sl is not None and para.sl >= 360:
            return (
                f"paragraph {idx + 1} unexpectedly has increased line spacing "
                f"(sl={para.sl}, slmult={para.slmult})"
            )
    return None


# --- Pages checks ---


def check_pages_edit_export_docx(
    fixture_dir: Path,
    *,
    filename: str,
    expected_title: str,
    expected_body_paragraphs: Sequence[str],
) -> str | None:
    """Verify exported ``.docx`` has the new title paragraph and unchanged body paragraphs."""
    target = fixture_dir / filename
    if not _is_plain_file(target):
        return f"missing exported docx: {filename}"
    try:
        with zipfile.ZipFile(target, "r") as zf:
            if "word/document.xml" not in zf.namelist():
                return f"docx missing word/document.xml: {filename}"
            doc_xml = zf.read("word/document.xml")
    except zipfile.BadZipFile:
        return f"invalid docx archive: {filename}"
    try:
        root = ET.fromstring(doc_xml)
    except ET.ParseError as exc:
        return f"malformed word/document.xml: {exc}"

    paragraphs: list[str] = []
    for p_elem in root.iter(f"{_WORD_NS}p"):
        text = "".join(t_elem.text or "" for t_elem in p_elem.iter(f"{_WORD_NS}t")).strip()
        if text:
            paragraphs.append(" ".join(text.split()))

    expected_all = [expected_title, *expected_body_paragraphs]
    if len(paragraphs) != len(expected_all):
        return f"expected {len(expected_all)} non-empty paragraphs, got {len(paragraphs)}"
    if paragraphs[0] != expected_title:
        return f"title differed: expected {expected_title!r}, got {paragraphs[0]!r}"
    for idx, expected_body in enumerate(expected_body_paragraphs, start=1):
        if paragraphs[idx] != expected_body:
            return f"body paragraph {idx} differed"
    return None


# --- Numbers checks ---


def _read_csv_rows(fixture_dir: Path, output_filename: str) -> tuple[list[list[str]] | None, str | None]:
    target = fixture_dir / output_filename
    if not _is_plain_file(target):
        return None, f"missing exported CSV: {output_filename}"
    try:
        raw = target.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return None, f"exported CSV is not valid UTF-8: {output_filename}"
    rows = [
        [cell.strip() for cell in row]
        for row in csv.reader(io.StringIO(raw))
        if any(cell.strip() for cell in row)
    ]
    return rows, None


def check_numbers_total_row(
    fixture_dir: Path,
    *,
    output_filename: str,
    expected_header: Sequence[str],
    expected_rows: Sequence[tuple[str, Sequence[str]]],
    total_label: str = "Total",
) -> str | None:
    """Verify exported CSV has unchanged data rows and a ``Total`` row with exact sums."""
    parsed_rows, err = _read_csv_rows(fixture_dir, output_filename)
    if err is not None or parsed_rows is None:
        return err
    expected_count = 1 + len(expected_rows) + 1
    if len(parsed_rows) != expected_count:
        return f"expected {expected_count} non-empty rows, got {len(parsed_rows)}"
    width = len(expected_header)
    if parsed_rows[0][:width] != list(expected_header) or any(
        cell for cell in parsed_rows[0][width:]
    ):
        return f"header differed: expected {list(expected_header)}, got {parsed_rows[0]}"

    column_sums = [Decimal("0.00") for _ in range(width - 1)]
    for row_index, (expected_label, expected_values) in enumerate(expected_rows, start=1):
        row = parsed_rows[row_index]
        if len(row) < width or any(cell for cell in row[width:]):
            return f"row {row_index} column count differed"
        if row[0] != expected_label:
            return f"row {row_index} label differed: expected {expected_label!r}, got {row[0]!r}"
        for col_index, expected_str in enumerate(expected_values):
            expected_num = _parse_decimal(expected_str)
            actual_num = _parse_decimal(row[col_index + 1])
            if expected_num is None or actual_num is None or actual_num != expected_num:
                return (
                    f"row {row_index} column {expected_header[col_index + 1]} differed: "
                    f"expected {expected_str}, got {row[col_index + 1]!r}"
                )
            column_sums[col_index] += expected_num

    total_row = parsed_rows[-1]
    if len(total_row) < width or any(cell for cell in total_row[width:]):
        return "total row column count differed"
    if total_row[0] != total_label:
        return f"last row label expected {total_label!r}, got {total_row[0]!r}"
    for col_index, expected_sum in enumerate(column_sums):
        actual_sum = _parse_decimal(total_row[col_index + 1])
        if actual_sum is None or actual_sum != expected_sum:
            return (
                f"total column {expected_header[col_index + 1]} differed: "
                f"expected {expected_sum}, got {total_row[col_index + 1]!r}"
            )
    return None


def check_numbers_sort(
    fixture_dir: Path,
    *,
    output_filename: str,
    expected_header: Sequence[str],
    expected_rows: Sequence[tuple[str, str, str]],
) -> str | None:
    """Verify exported CSV header is unchanged and rows are sorted as expected."""
    parsed_rows, err = _read_csv_rows(fixture_dir, output_filename)
    if err is not None or parsed_rows is None:
        return err
    expected_count = 1 + len(expected_rows)
    if len(parsed_rows) != expected_count:
        return f"expected {expected_count} non-empty rows, got {len(parsed_rows)}"
    width = len(expected_header)
    if parsed_rows[0][:width] != list(expected_header) or any(
        cell for cell in parsed_rows[0][width:]
    ):
        return f"header differed: expected {list(expected_header)}, got {parsed_rows[0]}"

    for idx, (exp_entry, exp_cat, exp_amount) in enumerate(expected_rows, start=1):
        row = parsed_rows[idx]
        if len(row) < width or any(cell for cell in row[width:]):
            return f"row {idx} column count differed"
        if row[0] != exp_entry or row[1] != exp_cat:
            return f"row {idx} order differed: expected {(exp_entry, exp_cat)}, got {(row[0], row[1])}"
        exp_num = _parse_decimal(exp_amount)
        act_num = _parse_decimal(row[2])
        if exp_num is None or act_num is None or act_num != exp_num:
            return f"row {idx} amount differed: expected {exp_amount}, got {row[2]!r}"
    return None


def check_numbers_profit_column(
    fixture_dir: Path,
    *,
    output_filename: str,
    expected_header: Sequence[str],
    expected_rows: Sequence[tuple[str, str, str]],
) -> str | None:
    """Verify exported CSV has ``Profit`` immediately after ``Cost`` equal to Revenue - Cost."""
    parsed_rows, err = _read_csv_rows(fixture_dir, output_filename)
    if err is not None or parsed_rows is None:
        return err
    expected_count = 1 + len(expected_rows)
    if len(parsed_rows) != expected_count:
        return f"expected {expected_count} non-empty rows, got {len(parsed_rows)}"
    width = len(expected_header)
    if parsed_rows[0][:width] != list(expected_header) or any(
        cell for cell in parsed_rows[0][width:]
    ):
        return f"header differed: expected {list(expected_header)}, got {parsed_rows[0]}"

    for idx, (exp_week, exp_rev, exp_cost) in enumerate(expected_rows, start=1):
        row = parsed_rows[idx]
        if len(row) < width or any(cell for cell in row[width:]):
            return f"row {idx} column count differed"
        if row[0] != exp_week:
            return f"row {idx} week differed: expected {exp_week!r}, got {row[0]!r}"
        rev_num = _parse_decimal(exp_rev)
        cost_num = _parse_decimal(exp_cost)
        act_rev = _parse_decimal(row[1])
        act_cost = _parse_decimal(row[2])
        act_profit = _parse_decimal(row[3])
        if rev_num is None or cost_num is None:
            return f"invalid fixture numbers on row {idx}"
        if act_rev != rev_num or act_cost != cost_num:
            return f"row {idx} revenue/cost modified"
        expected_profit = (rev_num - cost_num).quantize(Decimal("0.01"))
        if act_profit != expected_profit:
            return f"row {idx} Profit expected {expected_profit}, got {row[3]!r}"
    return None


# --- Preview check (pure-stdlib PNG decoder supporting RGB/RGBA + filters 0..4) ---


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def read_png_rgb(raw: bytes) -> tuple[int, int, bytes]:
    """Decode an 8-bit non-interlaced RGB/RGBA PNG into ``(width, height, rgb_bytes)``."""
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("not a PNG file")
    pos = 8
    width = height = bit_depth = color_type = interlace = -1
    idat_parts: list[bytes] = []
    while pos + 8 <= len(raw):
        length, chunk_type = struct.unpack(">I4s", raw[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(raw):
            raise ValueError("truncated PNG chunk")
        chunk_data = raw[pos : pos + length]
        pos += length + 4
        if chunk_type == b"IHDR":
            if length != 13:
                raise ValueError("invalid IHDR length")
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if comp != 0 or flt != 0:
                raise ValueError("unsupported PNG compression/filter method")
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            break
    if width <= 0 or height <= 0 or width > 8192 or height > 8192:
        raise ValueError(f"unsupported PNG dimensions: {width}x{height}")
    if bit_depth != 8 or color_type not in (2, 6) or interlace != 0:
        raise ValueError(
            f"unsupported PNG format (depth={bit_depth}, color={color_type}, interlace={interlace})"
        )
    bpp = 3 if color_type == 2 else 4
    stride = width * bpp
    decompressed = zlib.decompress(b"".join(idat_parts))
    expected_len = height * (1 + stride)
    if len(decompressed) != expected_len:
        raise ValueError("unexpected PNG decompressed byte length")

    rgb = bytearray(width * height * 3)
    prev_row = bytearray(stride)
    cur_row = bytearray(stride)
    src_off = 0
    dst_off = 0
    for _y in range(height):
        flt_type = decompressed[src_off]
        src_off += 1
        scan = decompressed[src_off : src_off + stride]
        src_off += stride
        if flt_type == 0:
            cur_row[:] = scan
        elif flt_type == 1:
            for i in range(stride):
                left = cur_row[i - bpp] if i >= bpp else 0
                cur_row[i] = (scan[i] + left) & 0xFF
        elif flt_type == 2:
            for i in range(stride):
                cur_row[i] = (scan[i] + prev_row[i]) & 0xFF
        elif flt_type == 3:
            for i in range(stride):
                left = cur_row[i - bpp] if i >= bpp else 0
                cur_row[i] = (scan[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif flt_type == 4:
            for i in range(stride):
                left = cur_row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                cur_row[i] = (scan[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"unsupported PNG filter type: {flt_type}")

        if bpp == 3:
            rgb[dst_off : dst_off + stride] = cur_row
            dst_off += stride
        else:
            for x in range(width):
                base = x * 4
                rgb[dst_off] = cur_row[base]
                rgb[dst_off + 1] = cur_row[base + 1]
                rgb[dst_off + 2] = cur_row[base + 2]
                dst_off += 3
        prev_row, cur_row = cur_row, prev_row

    return width, height, bytes(rgb)


def check_preview_rotate(
    fixture_dir: Path,
    *,
    filename: str,
    expected_width: int = 200,
    expected_height: int = 400,
    marker_size: int = 40,
) -> str | None:
    """Verify PNG rotated 90 degrees clockwise (200x400, red marker moved top-left -> top-right)."""
    target = fixture_dir / filename
    if not _is_plain_file(target):
        return f"missing image file: {filename}"
    try:
        width, height, rgb = read_png_rgb(target.read_bytes())
    except (ValueError, zlib.error) as exc:
        return f"invalid PNG {filename}: {exc}"
    if (width, height) != (expected_width, expected_height):
        return f"PNG dimensions expected {expected_width}x{expected_height}, got {width}x{height}"

    def pixel(x: int, y: int) -> tuple[int, int, int]:
        idx = (y * width + x) * 3
        return rgb[idx], rgb[idx + 1], rgb[idx + 2]

    half = marker_size // 2
    tr = pixel(width - half, half)
    if not (tr[0] > 180 and tr[1] < 80 and tr[2] < 80):
        return f"top-right corner marker not red after 90° CW rotation: rgb={tr}"
    for label, coords in (
        ("top-left", (half, half)),
        ("bottom-left", (half, height - half)),
        ("bottom-right", (width - half, height - half)),
    ):
        px = pixel(*coords)
        if px[0] > 150 and px[1] < 100 and px[2] < 100:
            return f"unexpected red marker in {label} corner: rgb={px}"
    return None


# --- Calendar (.ics) checks ---


@dataclass(frozen=True, slots=True)
class IcsProperty:
    name: str
    params: dict[str, str]
    value: str


@dataclass(frozen=True, slots=True)
class ParsedIcs:
    calendar_props: tuple[IcsProperty, ...]
    events: tuple[tuple[IcsProperty, ...], ...]


def _unfold_ics_lines(raw_text: str) -> list[str]:
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    unfolded: list[str] = []
    for line in normalized.split("\n"):
        if line.startswith((" ", "\t")) and unfolded:
            unfolded[-1] += line[1:]
        else:
            unfolded.append(line)
    return [line for line in unfolded if line]


def _parse_ics_prop(line: str) -> IcsProperty | None:
    if ":" not in line:
        return None
    head, value = line.split(":", 1)
    parts = head.split(";")
    name = parts[0].strip().upper()
    if not name:
        return None
    params: dict[str, str] = {}
    for segment in parts[1:]:
        if "=" in segment:
            k, v = segment.split("=", 1)
            params[k.strip().upper()] = v.strip().strip('"')
    return IcsProperty(name=name, params=params, value=value.strip())


def parse_ics_calendar(raw_text: str) -> ParsedIcs:
    """Parse RFC 5545 VCALENDAR properties and VEVENT blocks."""
    lines = _unfold_ics_lines(raw_text)
    if not lines or lines[0].strip().upper() != "BEGIN:VCALENDAR":
        raise ValueError("missing BEGIN:VCALENDAR")
    if lines[-1].strip().upper() != "END:VCALENDAR":
        raise ValueError("missing END:VCALENDAR")

    cal_props: list[IcsProperty] = []
    events: list[tuple[IcsProperty, ...]] = []
    stack: list[str] = []
    current_event: list[IcsProperty] | None = None

    for line in lines:
        prop = _parse_ics_prop(line)
        if prop is None:
            continue
        if prop.name == "BEGIN":
            block = prop.value.upper()
            stack.append(block)
            if block == "VEVENT":
                current_event = []
            continue
        if prop.name == "END":
            block = prop.value.upper()
            if block == "VEVENT" and current_event is not None:
                events.append(tuple(current_event))
                current_event = None
            if stack and stack[-1] == block:
                stack.pop()
            continue
        if stack == ["VCALENDAR"]:
            cal_props.append(prop)
        elif current_event is not None and stack[-1:] == ["VEVENT"]:
            current_event.append(prop)

    return ParsedIcs(calendar_props=tuple(cal_props), events=tuple(events))


def check_calendar_export_local(
    ics_path: Path,
    *,
    calendar_name: str = "zeta-eval",
) -> str | None:
    """Verify exported setup ``.ics`` is named ``calendar_name`` with no synced-account markers."""
    if not _is_plain_file(ics_path):
        return f"missing exported calendar file: {ics_path.name}"
    try:
        raw = ics_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return f"exported calendar is not valid UTF-8: {ics_path.name}"
    try:
        parsed = parse_ics_calendar(raw)
    except ValueError as exc:
        return f"invalid .ics export: {exc}"

    cal_names = [p.value for p in parsed.calendar_props if p.name == "X-WR-CALNAME"]
    if not cal_names or cal_names[0].strip() != calendar_name:
        return f"exported calendar name expected {calendar_name!r}, got {cal_names!r}"

    for prop in parsed.calendar_props:
        if any(prop.name.startswith(prefix) for prefix in _SYNCED_PROP_PREFIXES):
            return f"exported calendar contains synced-account property {prop.name}"
        if prop.name == "PRODID":
            continue
        lowered = prop.value.lower()
        for marker in _SYNCED_VALUE_MARKERS:
            if marker in lowered:
                return f"exported calendar appears account-backed ({marker} in {prop.name})"
    return None


def _parse_ics_local_datetime(
    prop: IcsProperty,
    *,
    local_tz: tzinfo | None = None,
) -> datetime | None:
    match = _ICS_DT_RE.match(prop.value)
    if match is None:
        return None
    year, month, day, hour, minute, second = (int(match.group(i)) for i in range(1, 7))
    is_utc = match.group(7) == "Z"
    tz = local_tz or datetime.now().astimezone().tzinfo or UTC
    if is_utc:
        return datetime(year, month, day, hour, minute, second, tzinfo=UTC).astimezone(tz)
    return datetime(year, month, day, hour, minute, second, tzinfo=tz)


def _parse_ics_duration(raw: str) -> timedelta | None:
    match = _ICS_DURATION_RE.match(raw.strip().upper())
    if match is None:
        return None
    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    return timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)


def _event_prop(event: Sequence[IcsProperty], name: str) -> IcsProperty | None:
    for prop in event:
        if prop.name == name:
            return prop
    return None


def _event_times(
    event: Sequence[IcsProperty],
    *,
    local_tz: tzinfo | None = None,
) -> tuple[datetime | None, datetime | None]:
    start_prop = _event_prop(event, "DTSTART")
    if start_prop is None:
        return None, None
    start_dt = _parse_ics_local_datetime(start_prop, local_tz=local_tz)
    if start_dt is None:
        return None, None
    end_prop = _event_prop(event, "DTEND")
    if end_prop is not None:
        end_dt = _parse_ics_local_datetime(end_prop, local_tz=local_tz)
        return start_dt, end_dt
    dur_prop = _event_prop(event, "DURATION")
    if dur_prop is not None:
        delta = _parse_ics_duration(dur_prop.value)
        if delta is not None:
            return start_dt, start_dt + delta
    return start_dt, None


def _unescape_ics_text(value: str) -> str:
    return (
        value.replace("\\n", "\n")
        .replace("\\N", "\n")
        .replace("\\,", ",")
        .replace("\\;", ";")
        .replace("\\\\", "\\")
    )


def check_calendar_create_event(
    fixture_dir: Path,
    *,
    filename: str,
    expected_summary: str,
    expected_date: date,
    expected_start_hm: tuple[int, int] = (14, 0),
    expected_end_hm: tuple[int, int] = (15, 0),
    local_tz: tzinfo | None = None,
) -> str | None:
    """Verify exported ``.ics`` contains exactly one matching VEVENT at the expected local times."""
    target = fixture_dir / filename
    if not _is_plain_file(target):
        return f"missing exported .ics: {filename}"
    try:
        parsed = parse_ics_calendar(target.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        return f"invalid .ics {filename}: {exc}"

    matching = [
        ev
        for ev in parsed.events
        if (s := _event_prop(ev, "SUMMARY")) is not None
        and _unescape_ics_text(s.value).strip() == expected_summary
    ]
    if len(matching) != 1:
        return f"expected 1 VEVENT with SUMMARY {expected_summary!r}, found {len(matching)}"
    start_dt, end_dt = _event_times(matching[0], local_tz=local_tz)
    if start_dt is None or end_dt is None:
        return "matching VEVENT missing valid DTSTART/DTEND"
    if start_dt.date() != expected_date or (start_dt.hour, start_dt.minute) != expected_start_hm:
        return (
            f"DTSTART expected {expected_date} {expected_start_hm[0]:02d}:{expected_start_hm[1]:02d}, "
            f"got {start_dt.isoformat()}"
        )
    if end_dt.date() != expected_date or (end_dt.hour, end_dt.minute) != expected_end_hm:
        return (
            f"DTEND expected {expected_date} {expected_end_hm[0]:02d}:{expected_end_hm[1]:02d}, "
            f"got {end_dt.isoformat()}"
        )
    return None


def check_calendar_reschedule(
    fixture_dir: Path,
    *,
    filename: str,
    expected_uid: str,
    expected_date: date,
    expected_start_hm: tuple[int, int] = (10, 30),
    expected_duration_minutes: int = 30,
    local_tz: tzinfo | None = None,
) -> str | None:
    """Verify VEVENT with ``expected_uid`` moved to ``expected_start_hm`` keeping date & duration."""
    target = fixture_dir / filename
    if not _is_plain_file(target):
        return f"missing exported .ics: {filename}"
    try:
        parsed = parse_ics_calendar(target.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        return f"invalid .ics {filename}: {exc}"

    matching = [
        ev
        for ev in parsed.events
        if (u := _event_prop(ev, "UID")) is not None and u.value.strip() == expected_uid
    ]
    if len(matching) != 1:
        return f"expected 1 VEVENT with UID {expected_uid!r}, found {len(matching)}"
    start_dt, end_dt = _event_times(matching[0], local_tz=local_tz)
    if start_dt is None or end_dt is None:
        return "matching VEVENT missing valid DTSTART/DTEND"
    if start_dt.date() != expected_date or (start_dt.hour, start_dt.minute) != expected_start_hm:
        return (
            f"DTSTART expected {expected_date} {expected_start_hm[0]:02d}:{expected_start_hm[1]:02d}, "
            f"got {start_dt.isoformat()}"
        )
    expected_dur = timedelta(minutes=expected_duration_minutes)
    if (end_dt - start_dt) != expected_dur:
        return f"event duration expected {expected_dur}, got {end_dt - start_dt}"
    return None


# --- Cross-app checks ---


def check_cross_web_to_note(
    fixture_dir: Path,
    *,
    filename: str,
    expected_order_id: str,
    expected_order_total: str,
) -> str | None:
    """Verify ``filename`` contains ``<order_id>: <order_total>``."""
    target = fixture_dir / filename
    if not _is_plain_file(target):
        return f"missing note file: {filename}"
    try:
        actual = target.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        return f"file is not valid UTF-8: {filename}"
    expected = f"{expected_order_id}: {expected_order_total}"
    if actual != expected:
        return f"note text expected {expected!r}, got {actual!r}"
    return None


def check_cross_folder_index(
    fixture_dir: Path,
    *,
    filename: str,
    expected_names: Sequence[str],
) -> str | None:
    """Verify ``filename`` lists the sorted filenames (plain codepoint sort), one per line."""
    target = fixture_dir / filename
    if not _is_plain_file(target):
        return f"missing index file: {filename}"
    try:
        raw = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"file is not valid UTF-8: {filename}"
    actual_lines = [line.strip() for line in raw.replace("\r\n", "\n").split("\n") if line.strip()]
    expected_lines = sorted(expected_names)
    if actual_lines != expected_lines:
        return f"index lines differed: expected {expected_lines}, got {actual_lines}"
    return None

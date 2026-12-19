"""Deterministic, fixture-only pass checks for the macOS computer-use suite."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from evals._headless import ParsedHeadlessStream


def _is_plain_file(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()


def _is_plain_dir(path: Path) -> bool:
    return not path.is_symlink() and path.is_dir()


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
        entry.name
        for entry in new_path.iterdir()
        if entry.name != ".DS_Store"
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


def check_numbers_total_row(
    fixture_dir: Path,
    *,
    output_filename: str,
    expected_header: Sequence[str],
    expected_rows: Sequence[tuple[str, Sequence[str]]],
    total_label: str = "Total",
) -> str | None:
    """Verify exported CSV has unchanged data rows and a ``Total`` row with exact sums."""
    target = fixture_dir / output_filename
    if not _is_plain_file(target):
        return f"missing exported CSV: {output_filename}"
    try:
        raw = target.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return f"exported CSV is not valid UTF-8: {output_filename}"
    parsed_rows = [
        [cell.strip() for cell in row]
        for row in csv.reader(io.StringIO(raw))
        if any(cell.strip() for cell in row)
    ]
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


def check_required_target_app(
    required_bundle_id: str,
    stream: ParsedHeadlessStream,
) -> str | None:
    """Require at least one ``computer`` call while ``required_bundle_id`` was targeted."""
    if required_bundle_id.strip().lower() not in stream.computer_call_targets:
        return f"no computer call while {required_bundle_id} was targeted"
    return None

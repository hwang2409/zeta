"""Format the telemetry section of the shared slash status projection."""

from collections.abc import Mapping, Sequence
from typing import Any


def _display_health_value(key: str, value: Any) -> str:
    from datetime import UTC, datetime

    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return "true" if value else "false"
    if key == "uptime_ns" or key.endswith("_age_ns"):
        return f"{value / 1e9:.2f} s"
    if key == "raw_retained_ns":
        return f"{value / 3.6e12:.2f} h"
    if key.endswith("_ns"):
        return datetime.fromtimestamp(value / 1e9, UTC).isoformat(timespec="seconds")
    return str(value)


def _format_observation_counts(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return [f"  {row['kind']} {row['outcome']}/{row['reason']}: {row['count']}" for row in rows] or [
        "  observations: none recorded"
    ]


def _display_volume_stat(value: Any) -> str:
    return "unavailable" if value is None else str(value)


def _format_volume_retained(label: str, comp: Mapping[str, Any]) -> str:
    return (
        f"  {label}: start={_display_volume_stat(comp.get('start'))} "
        f"end={_display_volume_stat(comp.get('end'))} "
        f"peak={_display_volume_stat(comp.get('peak'))} "
        f"net change={_display_volume_stat(comp.get('net_change'))} "
        f"peak excursion={_display_volume_stat(comp.get('peak_excursion'))}"
    )


def _format_volume_7d(volume: Mapping[str, Any] | None) -> list[str]:
    if volume is None:
        return ["  volume 7d: unavailable"]
    window_start = _display_health_value("window_start_ns", volume.get("window_start_ns"))
    window_end = _display_health_value("window_end_ns", volume.get("window_end_ns"))
    last_sample = _display_health_value("last_sample_ns", volume.get("last_sample_ns"))
    first_full = _display_health_value(
        "first_fully_covered_hour_ns", volume.get("first_fully_covered_hour_ns"),
    )
    summary = volume["summary"]
    acc = summary["accepted_observations"]
    uniq = summary["new_unique_blob_bytes"]
    canon = summary["canonical_bytes"]
    comp = summary["logical_compressed_bytes"]
    wire = summary["wire_bytes"]
    lines = [
        (
            f"  volume 7d state: {volume['state']} "
            f"(covered {volume['covered_days']}/7 days, {volume['covered_hours']}/168 hours; "
            f"uncovered {volume['uncovered_days']} days, {volume['uncovered_hours']} hours)"
        ),
        f"  volume 7d window: {window_start} .. {window_end}",
        f"  volume 7d last sample: {last_sample}",
        f"  volume 7d first full hour: {first_full}",
        (
            f"  volume 7d accepted observations: total={acc['total']} "
            f"low={_display_volume_stat(acc['low'])} "
            f"p50={_display_volume_stat(acc['p50'])} "
            f"p95={_display_volume_stat(acc['p95'])}"
        ),
        (
            f"  volume 7d canonical bytes: known={canon['known_bytes']} "
            f"({canon['known_observations']} known, {canon['unknown_observations']} unknown) "
            f"low={_display_volume_stat(canon['low'])} "
            f"p50={_display_volume_stat(canon['p50'])} "
            f"p95={_display_volume_stat(canon['p95'])}"
        ),
        (
            f"  volume 7d logical compressed bytes: known={comp['known_bytes']} "
            f"({comp['known_observations']} known, {comp['unknown_observations']} unknown) "
            f"low={_display_volume_stat(comp['low'])} "
            f"p50={_display_volume_stat(comp['p50'])} "
            f"p95={_display_volume_stat(comp['p95'])}"
        ),
        (
            f"  volume 7d new unique blob bytes: total={uniq['total']} "
            f"low={_display_volume_stat(uniq['low'])} "
            f"p50={_display_volume_stat(uniq['p50'])} "
            f"p95={_display_volume_stat(uniq['p95'])}"
        ),
        (
            f"  volume 7d wire bytes: known={wire['known_bytes']} "
            f"({wire['known_observations']} known, {wire['unknown_observations']} unknown) "
            f"low={_display_volume_stat(wire['low'])} "
            f"p50={_display_volume_stat(wire['p50'])} "
            f"p95={_display_volume_stat(wire['p95'])}"
        ),
    ]
    retained = volume["retained"]
    for name in ("db_bytes", "wal_bytes", "shm_bytes", "journal_bytes", "spool_bytes", "used_bytes"):
        lines.append(_format_volume_retained(f"volume 7d retained {name.replace('_', ' ')}", retained[name]))
    partial = volume["current_partial"]
    if partial is None:
        lines.append("  volume 7d current partial: unavailable")
        return lines
    p_content = partial["content"]
    through = _display_health_value("covered_through_ns", partial["covered_through_ns"])
    lines.append(
        f"  volume 7d current partial: through {through} ({partial['covered_hours']}h covered), "
        f"accepted={p_content['accepted_observations']}, "
        f"canonical={p_content['canonical_bytes_known']} "
        f"({p_content['canonical_observations_known']} known, {p_content['canonical_observations_unknown']} unknown), "
        f"compressed={p_content['logical_compressed_bytes_known']} "
        f"({p_content['compressed_observations_known']} known, {p_content['compressed_observations_unknown']} unknown), "
        f"unique={p_content['new_unique_blob_bytes']}, "
        f"wire={p_content['known_wire_bytes']} "
        f"({p_content['wire_observations_known']} known, {p_content['wire_observations_unknown']} unknown)"
    )
    lines.append(
        _format_volume_retained(
            "volume 7d current partial retained used bytes", partial["retained"]["used_bytes"],
        )
    )
    return lines


def _format_health_section(section: str, values: Mapping[str, Any] | None, *, prefix: str = "otel") -> list[str]:
    heading = f"{prefix} {section} health:"
    if values is None:
        return [f"{heading} unavailable"]
    lines = [heading]
    for key, value in values.items():
        if key == "observations":
            lines.extend(_format_observation_counts(value))
        elif key == "volume_7d":
            lines.extend(_format_volume_7d(value))
        else:
            label = key.removesuffix("_ns").replace("_", " ")
            if key == "capacity_warning" and value is None and values.get("capacity_state") is not None:
                display = "none"
            else:
                display = _display_health_value(key, value)
            lines.append(f"  {label}: {display}")
    return lines


def format_otel_health(live: Mapping[str, Any] | None, *, parent: bool = False) -> list[str]:
    if live is None:
        return []
    prefix = "parent otel" if parent else "otel"
    last_export = _display_health_value("last_export_ns", live["last_export_ns"])
    return [
        f"{prefix} receiver state: {live['receiver'] or 'unavailable'}",
        f"{prefix} last export: {live['last_export'] or 'unavailable'} · {last_export}",
        *(
            line
            for section, values in live["health"].items()
            for line in _format_health_section(section, values, prefix=prefix)
        ),
    ]

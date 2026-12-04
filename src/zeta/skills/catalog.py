"""Discover and load markdown skills for one session."""

from __future__ import annotations

import os
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

from .discovery import (
    MarkdownDocument,
    contained_path,
    discover_markdown,
    discover_session_items,
    is_slash_safe_name,
    read_markdown,
    snapshot_metadata,
)

SKILL_INDEX_BYTE_LIMIT = 32 * 1024
_PACKAGED_SKILLS_DIR = Path(__file__).parent


@dataclass(frozen=True, slots=True)
class SkillMeta:
    name: str
    description: str
    keywords: list[str]
    path: Path
    source: str = ""
    # Keep the discovery root independent from later filesystem changes.
    skills_root: Path | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class LiveSkillProjection:
    skills: dict[str, SkillMeta]
    notices: tuple[str, ...]
    warning_notices: frozenset[str]


@dataclass(frozen=True, slots=True)
class SkillCatalog:
    skills: tuple[SkillMeta, ...]
    notices: tuple[str, ...] = ()

    @classmethod
    def empty(cls) -> SkillCatalog:
        """Return an explicit empty catalog for isolated tests."""

        return cls(())

    def index(self) -> str:
        """Render a bounded, deterministic skill index for the system prompt."""

        prefix = ["<zeta-skills>", "Available skills:"]
        suffix = ["</zeta-skills>"]
        entries = [
            f"- {escape(skill.name, quote=True)}: "
            f"{escape(skill.description, quote=True)}"
            for skill in self.skills
        ]
        if not entries:
            return "\n".join(prefix + ["- none"] + suffix)

        entry_bytes = [len(entry.encode("utf-8")) for entry in entries]
        base_bytes = (
            len("\n".join(prefix).encode("utf-8"))
            + 1
            + len("\n".join(suffix).encode("utf-8"))
        )
        total_all = base_bytes + sum(entry_bytes) + len(entries)
        if total_all <= SKILL_INDEX_BYTE_LIMIT:
            return "\n".join(prefix + entries + suffix)

        total_entries = len(entries)
        # Accumulate entries while reserving space for the omission footer.
        used = base_bytes
        count = 0
        for size in entry_bytes:
            next_used = used + size + 1
            omitted = total_entries - (count + 1)
            footer_bytes = (
                len(f"- ...{omitted} more skills omitted".encode()) + 1
                if omitted
                else 0
            )
            if next_used + footer_bytes > SKILL_INDEX_BYTE_LIMIT:
                break
            used = next_used
            count += 1

        omitted = total_entries - count
        lines = prefix + entries[:count]
        if omitted:
            lines.append(f"- ...{omitted} more skills omitted")
        lines.extend(suffix)
        return "\n".join(lines)

    def find(self, name: str) -> SkillMeta:
        for skill in self.skills:
            if skill.name == name:
                return skill
        available = ", ".join(skill.name for skill in self.skills) or "none"
        raise ValueError(f"unknown skill {name!r}; available skills: {available}")

    def load(self, name: str) -> str:
        return load_skill(self.find(name))

    def to_snapshot(self) -> list[dict[str, object]]:
        """Return the discovery result in a session-metadata-safe shape."""

        snapshots = []
        for skill in self.skills:
            snapshot = snapshot_metadata(
                name=skill.name,
                description=skill.description,
                source=skill.source,
                path=skill.path,
                root_name="skills_root",
                root=skill.skills_root or skill.path.parent,
            )
            snapshot["keywords"] = list(skill.keywords)
            snapshots.append(snapshot)
        return snapshots

    @classmethod
    def from_snapshot(cls, value: object) -> SkillCatalog:
        """Restore a catalog snapshot without discovering the filesystem."""

        if type(value) is not list:
            raise ValueError("skill catalog snapshot must be a list")
        skills: list[SkillMeta] = []
        for item in value:
            if type(item) is not dict:
                raise ValueError("skill catalog snapshot entries must be mappings")
            name = item.get("name")
            description = item.get("description")
            keywords = item.get("keywords")
            path = item.get("path")
            source = item.get("source", "")
            skills_root = item.get("skills_root")
            if skills_root is None:
                # Older snapshots stored resolved skill paths. Their parent
                # remains a stable root even if the original directory moves.
                skills_root = str(Path(path).parent) if type(path) is str else None
            if (
                type(name) is not str
                or type(description) is not str
                or type(keywords) is not list
                or any(type(keyword) is not str for keyword in keywords)
                or type(path) is not str
                or type(source) is not str
                or type(skills_root) is not str
            ):
                raise ValueError("skill catalog snapshot entry is invalid")
            skills.append(
                SkillMeta(
                    name=name,
                    description=description,
                    keywords=keywords,
                    path=Path(path),
                    source=source,
                    skills_root=Path(skills_root),
                )
            )
        return cls(tuple(skills))


type SkillRootsSignature = tuple[tuple[str, tuple[int, int, int, int] | None], ...]


def prepare_slash_projection(
    catalog: SkillCatalog, builtins: Collection[str], custom: Collection[str]
) -> LiveSkillProjection:
    skills: dict[str, SkillMeta] = {}
    notices = list(catalog.notices)
    for skill in catalog.skills:
        if skill.name in builtins:
            notice = f"ignored skill {skill.path}: shadows built-in /{skill.name}"
        elif skill.name in custom:
            notice = f"ignored skill {skill.path}: shadows custom command /{skill.name}"
        else:
            skills[skill.name] = skill
            continue
        notices.append(notice)
    return LiveSkillProjection(skills, tuple(notices), frozenset(notices))


def _skills_dir(home: Path) -> Path:
    return home / "skills"


def skill_roots_signature(
    *, home: str | Path, project_dir: str | Path
) -> SkillRootsSignature:
    """Return directory entries and document stats for every discovery tier."""

    roots = (
        _PACKAGED_SKILLS_DIR,
        _skills_dir(Path(home)),
        Path(project_dir) / ".zeta" / "skills",
    )
    signature: list[tuple[str, tuple[int, int, int, int] | None]] = []
    for root in roots:
        root_str = str(root)
        try:
            with os.scandir(root) as scanner:
                entries = sorted(scanner, key=lambda entry: entry.name)
            root_stat = root.stat()
            signature.append(
                (
                    root_str,
                    (
                        root_stat.st_mtime_ns,
                        root_stat.st_size,
                        root_stat.st_ino,
                        root_stat.st_mode,
                    ),
                )
            )
        except OSError:
            signature.append((root_str, None))
            continue
        for entry in entries:
            is_dir = entry.is_dir()
            if is_dir:
                doc_path = os.path.join(entry.path, "SKILL.md")
                try:
                    stat = os.stat(doc_path)
                    value = (stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_mode)
                except OSError:
                    value = None
                signature.append((doc_path, value))
            else:
                name = entry.name
                if len(name) < 3 or name[-3:].casefold() != ".md":
                    continue
                try:
                    stat = entry.stat()
                    value = (stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_mode)
                except OSError:
                    value = None
                signature.append((entry.path, value))
    return tuple(signature)


def _document_path(path: Path) -> Path:
    return path / "SKILL.md" if path.is_dir() else path


def build_skill(document: MarkdownDocument, source: str) -> SkillMeta:
    """Validate one parsed skill document into catalog metadata."""

    keywords = document.metadata.get("keywords", [])
    if type(keywords) is not list or any(
        type(item) is not str or not item.strip() for item in keywords
    ):
        raise ValueError(
            f"skill {document.path} frontmatter keywords must be a list of strings"
        )
    name = document.metadata["name"]
    description = document.metadata["description"]
    assert isinstance(name, str)
    assert isinstance(description, str)
    return SkillMeta(
        name=name,
        description=description,
        keywords=keywords,
        path=document.entry_path.absolute(),
        source=source,
        skills_root=document.root,
    )


def discover_skills(
    home: Path,
    *,
    source: str = "",
    notices: list[str] | None = None,
    capture: Callable[[SkillMeta, MarkdownDocument], None] | None = None,
    skills_dir: Path | None = None,
) -> list[SkillMeta]:
    """Discover one tier of flat and Claude-Code-style skills."""

    return discover_markdown(
        skills_dir or _skills_dir(home),
        kind="skill",
        build=lambda document: build_skill(document, source),
        notices=notices,
        capture=capture,
        document_name="SKILL.md",
    )


def discover_session_skills(
    *, home: str | Path | None = None, project_dir: str | Path | None = None,
    capture: Callable[[SkillMeta, MarkdownDocument], None] | None = None,
) -> SkillCatalog:
    """Discover packaged, home, and project skills for one session."""

    skills, notices = discover_session_items(
        home=home,
        project_dir=project_dir,
        packaged=lambda notices: discover_skills(
            _PACKAGED_SKILLS_DIR.parent,
            source="packaged",
            notices=notices,
            skills_dir=_PACKAGED_SKILLS_DIR,
            capture=capture,
        ),
        discover=lambda root, source, notices: discover_skills(
            root, source=source, notices=notices, capture=capture
        ),
    )
    return SkillCatalog(skills, notices)


def discover_packaged_skills() -> SkillCatalog:
    """Discover the skills shipped in the installed zeta package."""

    return SkillCatalog(
        tuple(
            discover_skills(
                _PACKAGED_SKILLS_DIR.parent,
                source="packaged",
                skills_dir=_PACKAGED_SKILLS_DIR,
            )
        )
    )


def load_skill(meta: SkillMeta) -> str:
    """Load the prompt body for one discovered skill."""

    document = _document_path(meta.path)
    skills_root = meta.skills_root or meta.path.parent
    resolved_document = contained_path(document, skills_root, "skill")
    _, body = read_markdown(resolved_document, "skill")
    return body


def load_skill_prompt(meta: SkillMeta) -> str:
    """Load a skill body and expose resources for directory skills."""

    body = load_skill(meta)
    if meta.path.is_dir():
        body += f"\n\nSkill resources directory: {meta.path}"
    return body


__all__ = [
    "SKILL_INDEX_BYTE_LIMIT",
    "LiveSkillProjection",
    "SkillCatalog",
    "SkillMeta",
    "build_skill",
    "discover_packaged_skills",
    "discover_session_skills",
    "discover_skills",
    "is_slash_safe_name",
    "load_skill",
    "load_skill_prompt",
    "prepare_slash_projection",
]

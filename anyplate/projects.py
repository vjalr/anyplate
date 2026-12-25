"""Projects: experiments that stay put between sessions.

A project is a plain folder on this computer. Nothing is hidden in a database,
so a project can be copied to a colleague, put in a shared drive, backed up, or
opened in Finder and read with ordinary tools. If anyplate disappears tomorrow
the folder still makes sense.

    ~/anyplate/My screen/
        project.json          what it is, when it changed
        design/               plate layouts and the plan they came from
        plates/               source and destination plate designs
        transfers/            dispenser transfer lists
        results/              readings as they came off the instrument
        analysis/             reports, curves, synergy, every table
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

SECTIONS = ("design", "plates", "transfers", "results", "analysis")
MANIFEST = "project.json"


class ProjectError(Exception):
    """Raised when a project cannot be made, found or changed."""


def default_home() -> Path:
    """Where projects live unless the user says otherwise."""
    return Path.home() / "anyplate"


def safe_name(name: str) -> str:
    """A folder name that will survive every operating system.

    Keeps the name readable rather than hashing it, because the whole point is
    that the folder can be found in Finder.
    """
    # Only the characters an operating system genuinely refuses. Stripping
    # anything else quietly renames the project the user asked for, and the
    # name is also the folder they will go looking for in Finder.
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "", str(name)).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip(". ")
    if not cleaned:
        raise ProjectError("A project needs a name with at least one letter or number.")
    return cleaned[:80]


@dataclass
class Project:
    """One experiment, and the folder holding it."""

    name: str
    folder: Path
    created: str = ""
    changed: str = ""
    note: str = ""

    def section(self, which: str) -> Path:
        if which not in SECTIONS:
            raise ProjectError(f"'{which}' is not one of: {', '.join(SECTIONS)}.")
        path = self.folder / which
        path.mkdir(parents=True, exist_ok=True)
        return path

    def files(self, which: str | None = None) -> list[Path]:
        """Every file in one section, or in all of them, newest first."""
        wanted = [which] if which else list(SECTIONS)
        found: list[Path] = []
        for name in wanted:
            folder = self.folder / name
            if folder.exists():
                found += [p for p in sorted(folder.rglob("*")) if p.is_file()]
        return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)

    def put(self, which: str, filename: str, data: bytes) -> Path:
        """Save a file into a section, never overwriting silently.

        A file whose contents the section already holds under that name is
        not written again. People routinely choose a file anyplate itself
        wrote into the project a moment earlier, and a folder that fills up
        with "reading (2).csv", "reading (3).csv" makes it hard to tell which
        copy anything was run on. A file with the same name but different
        contents is a different file and still gets a number.
        """
        folder = self.section(which)
        stem = Path(filename).name or "file"
        target = folder / stem
        if target.exists():
            if target.read_bytes() == data:
                return target
            base, suffix = target.stem, target.suffix
            count = 2
            while target.exists():
                target = folder / f"{base} ({count}){suffix}"
                if target.exists() and target.read_bytes() == data:
                    return target
                count += 1
        target.write_bytes(data)
        self.touch()
        return target

    def touch(self) -> None:
        self.changed = dt.datetime.now().isoformat(timespec="seconds")
        self.save()

    def save(self) -> None:
        record = asdict(self)
        record.pop("folder", None)
        (self.folder / MANIFEST).write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    def summary(self) -> dict:
        """Counts per section, for showing the project at a glance."""
        return {name: len(self.files(name)) for name in SECTIONS}


@dataclass
class Workspace:
    """The folder that holds every project."""

    home: Path = field(default_factory=default_home)

    def __post_init__(self) -> None:
        self.home = Path(self.home).expanduser()
        self.home.mkdir(parents=True, exist_ok=True)

    def _read(self, folder: Path) -> Project | None:
        manifest = folder / MANIFEST
        if not manifest.exists():
            return None
        try:
            record = json.loads(manifest.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        return Project(name=record.get("name", folder.name), folder=folder,
                       created=record.get("created", ""),
                       changed=record.get("changed", ""),
                       note=record.get("note", ""))

    def list(self) -> list[Project]:
        """Every project, most recently changed first."""
        found = [p for p in (self._read(child)
                             for child in sorted(self.home.iterdir())
                             if child.is_dir()) if p is not None]
        return sorted(found, key=lambda p: p.changed or p.created, reverse=True)

    def create(self, name: str, note: str = "") -> Project:
        folder = self.home / safe_name(name)
        if folder.exists():
            raise ProjectError(
                f"A project called '{safe_name(name)}' already exists. "
                "Open it, or pick another name.")
        folder.mkdir(parents=True)
        now = dt.datetime.now().isoformat(timespec="seconds")
        project = Project(name=safe_name(name), folder=folder, created=now,
                          changed=now, note=note)
        for section in SECTIONS:
            (folder / section).mkdir(exist_ok=True)
        project.save()
        return project

    def open(self, name: str) -> Project:
        folder = self.home / safe_name(name)
        project = self._read(folder)
        if project is None:
            raise ProjectError(f"No project called '{name}' in {self.home}.")
        return project

    def rename(self, old: str, new: str) -> Project:
        project = self.open(old)
        target = self.home / safe_name(new)
        if target.exists():
            raise ProjectError(f"'{safe_name(new)}' already exists.")
        project.folder.rename(target)
        project.folder, project.name = target, safe_name(new)
        project.touch()
        return project

    def delete(self, name: str) -> None:
        """Remove a project and everything in it. There is no undo."""
        project = self.open(name)
        shutil.rmtree(project.folder)

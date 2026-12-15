#!/usr/bin/env python3
# Copyright (C) 2025 Steel Security Advisors LLC
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fail when any lockfile in the repository pins a version with a known advisory.

OpenSSF Scorecard's Vulnerabilities check reads every lockfile on ``main``
through OSV and reports after the merge. On 2026-12-08 it reported 32: 30
against ``filelock`` (in ``uv.lock`` and ``requirements/ci/torch-cpu.txt``)
and two against ``serde_json`` in ``rust_crypto/Cargo.lock``
(RUSTSEC-2026-0649, RUSTSEC-2026-0650). ``pip-audit`` named the first 30 on
the pull request. Nothing named the Rust pair: no lane audited ``Cargo.lock``
or the browser tests' ``package-lock.json``, and Dependabot had no ``cargo``
entry to propose the update.

This gate asks OSV the same question for every pin in every tracked lockfile
and exits non-zero on the first run that finds one, so a vulnerable pin fails
the pull request that carries it (or the first pull request after the advisory
is published) instead of scoring 0 afterwards.

It needs the network (``api.osv.dev``). A lockfile that cannot be parsed or a
lookup that cannot complete exits 2: an audit that did not run must look like
neither a clean one (0) nor a finding (1). Pure stdlib, so the lane installs
nothing to run it.

An advisory with no fixed release in a pin that cannot be removed (orjson
3.13.0 is the newest release and nixtla requires orjson at every version)
would otherwise block every pull request with nothing anyone could do about
it. ``.lockfile-acceptances.toml`` is this gate's accepted-risk ledger, under
the same rules as ``.trivyignore``: every entry names one advisory against one
exact pin, records the reason, and expires. An acceptance is honoured only
while the advisory still lists no fixed release -- the day a fix is published,
or the entry expires, or the pin moves, the gate fails again and forces the
upgrade or a re-review. An entry that matches no current finding fails the
gate too, so the ledger cannot outlive what it accepts.

Usage::

    python scripts/check_lockfile_advisories.py
"""

from __future__ import annotations

import argparse
import datetime
import http.client
import json
import re
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
OSV_API = "https://api.osv.dev/v1"
#: OSV accepts at most 1000 queries per batch request.
BATCH = 500
#: Tries per request. This gate blocks every pull request on a third-party
#: API, so one dropped connection or 5xx must not fail the lane.
ATTEMPTS = 3

#: Everything that means the audit did not run: an unreadable or malformed
#: lockfile, ``git ls-files`` failing, a refused, reset or timed-out connection
#: (``OSError`` is the base of urllib's ``URLError`` and ``HTTPError``), a
#: truncated body, or an answer that is not the shape OSV documents. Uncaught,
#: any of them ends the run with a traceback and exit 1, the code for a finding.
CANNOT_RUN: tuple[type[Exception], ...] = (
    OSError,
    subprocess.SubprocessError,
    http.client.HTTPException,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
)

#: ``(method, url, body) -> decoded JSON``; replaced in the tests.
Transport = Callable[[str, str, "dict[str, Any] | None"], "dict[str, Any]"]


@dataclass(frozen=True)
class Pin:
    """One locked package version and the file that pins it."""

    source: str
    ecosystem: str
    name: str
    version: str

    def __post_init__(self) -> None:
        """Refuse a pin OSV cannot be asked about: it would match nothing and pass."""
        for field in ("name", "version"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} is {value!r}, not a non-empty string")


@dataclass(frozen=True)
class Finding:
    """An advisory that applies to a pin."""

    pin: Pin
    advisory: str
    summary: str
    fixed: tuple[str, ...]


#: The accepted-risk ledger, at the repository root beside ``.trivyignore``.
ACCEPTANCES_FILE = ".lockfile-acceptances.toml"

#: Exactly the keys one ``[[acceptance]]`` entry carries. A key this set does
#: not name is refused: a misspelt ``expires`` must not read as "never".
_ACCEPTANCE_KEYS = frozenset({"advisory", "package", "version", "expires", "reason"})


@dataclass(frozen=True)
class Acceptance:
    """One advisory accepted against one exact pin, for a reason, until a date."""

    advisory: str
    package: str
    version: str
    expires: datetime.date
    reason: str

    def __post_init__(self) -> None:
        """Refuse an entry that could match nothing or explain nothing."""
        for field in ("advisory", "package", "version", "reason"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"acceptance {field} is {value!r}, not a non-empty string")
        if not isinstance(self.expires, datetime.date) or isinstance(
            self.expires, datetime.datetime
        ):
            raise ValueError(f"acceptance expires is {self.expires!r}, not a TOML local date")

    def matches(self, finding: Finding) -> bool:
        """Whether this entry names ``finding``'s advisory against its exact pin."""
        return (
            self.advisory == finding.advisory
            and self.package == finding.pin.name
            and self.version == finding.pin.version
        )


def load_acceptances(root: Path) -> list[Acceptance]:
    """The ledger's entries; an absent ledger is an empty one.

    Raises ``ValueError`` on a ledger that cannot be read as written: a
    malformed entry silently dropped would waive an advisory invisibly.
    """
    path = root / ACCEPTANCES_FILE
    if not path.exists():
        return []
    data = tomllib.loads(_read(path))
    if set(data) - {"acceptance"}:
        raise ValueError(f"{ACCEPTANCES_FILE}: unknown table {sorted(set(data) - {'acceptance'})}")
    entries = data.get("acceptance", [])
    if not isinstance(entries, list):
        raise ValueError(f"{ACCEPTANCES_FILE}: [[acceptance]] is not an array of tables")
    acceptances = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != _ACCEPTANCE_KEYS:
            raise ValueError(
                f"{ACCEPTANCES_FILE}: entry {index + 1} must carry exactly the keys "
                f"{sorted(_ACCEPTANCE_KEYS)}; it has {sorted(entry) if isinstance(entry, dict) else entry!r}"
            )
        acceptances.append(Acceptance(**entry))
    return acceptances


def apply_acceptances(
    findings: list[Finding], acceptances: list[Acceptance], today: datetime.date
) -> tuple[list[tuple[Finding, Acceptance]], list[tuple[Finding, str]], list[Acceptance]]:
    """Split ``findings`` into accepted and failing, and name the unused entries.

    A finding is accepted only while all three hold: an entry names its
    advisory against its exact pin, the advisory still lists no fixed release,
    and the entry has not expired. An entry that matched a finding counts as
    used even when the acceptance no longer holds, so the failure says why
    (fix released, or expired) instead of also calling the entry stale.
    """
    accepted: list[tuple[Finding, Acceptance]] = []
    failing: list[tuple[Finding, str]] = []
    used: set[int] = set()
    for finding in findings:
        entry = next((a for a in acceptances if a.matches(finding)), None)
        if entry is None:
            failing.append((finding, ""))
            continue
        used.add(id(entry))
        if finding.fixed:
            failing.append(
                (
                    finding,
                    f"; {ACCEPTANCES_FILE} accepts it, but a fix exists: upgrade and drop the entry",
                )
            )
        elif today >= entry.expires:
            failing.append(
                (finding, f"; its {ACCEPTANCES_FILE} acceptance expired {entry.expires}: re-review")
            )
        else:
            accepted.append((finding, entry))
    unused = [a for a in acceptances if id(a) not in used]
    return accepted, failing, unused


def _pypi_pin(source: str, name: str, version: str) -> Pin:
    """A PyPI pin as advisories name it.

    The name is normalised (PEP 503: ``Flask_Cors`` is ``flask-cors``) and a
    local version label (``2.14.0+cpu``) is dropped: advisories are filed
    against the public release it was built from.
    """
    return Pin(source, "PyPI", re.sub(r"[-_.]+", "-", name).lower(), version.partition("+")[0])


def _package_tables(text: str) -> list[dict[str, Any]]:
    """The ``[[package]]`` tables of a uv or Cargo lockfile.

    Both tools list the project itself, so a lockfile with none is not one.
    """
    packages = tomllib.loads(text).get("package")
    if not isinstance(packages, list) or not packages:
        raise ValueError("no [[package]] table")
    return packages


#: uv sources that are the workspace's own trees, not a fetched release.
_UV_LOCAL_SOURCES = frozenset({"editable", "virtual", "directory"})


def uv_lock_pins(text: str, source: str) -> list[Pin]:
    """Every fetched package in a ``uv.lock``, across all of its forks.

    That is every package but the workspace's own: a registry, direct-URL,
    archive or git source is audited by name and version, as OSV-Scanner
    does. An entry with no ``source``, ``name`` or ``version`` raises:
    skipping it would leave that package unaudited behind a passing run.
    """
    return [
        _pypi_pin(source, pkg["name"], pkg["version"])
        for pkg in _package_tables(text)
        if not _UV_LOCAL_SOURCES & pkg["source"].keys()
    ]


_EXACT_PIN = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([0-9A-Za-z.!+_-]+)(?=[\s;]|$)"
)


#: pip options that say where or how to fetch and add no requirement. Any
#: other option raises: ``-r``, ``-c`` and ``-e`` bring in requirements this
#: file does not list, so skipping one would pass a partial scan.
_FETCH_OPTIONS = frozenset(
    {
        "-i",
        "--index-url",
        "--extra-index-url",
        "--no-index",
        "-f",
        "--find-links",
        "--trusted-host",
        "--no-binary",
        "--only-binary",
        "--prefer-binary",
        "--pre",
        "--require-hashes",
        "--use-feature",
    }
)


def requirements_pins(text: str, source: str) -> list[Pin]:
    """Every ``name==version`` requirement of a compiled requirements file.

    A requirement that is not an exact pin (a range, a wildcard, a URL) names
    no version to audit, and an include (``-r``, ``-c``) or editable (``-e``)
    names requirements that are not in this file. Both raise.
    """
    pins = []
    for line in text.replace("\\\n", " ").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            option = re.split(r"[\s=]", line, maxsplit=1)[0]
            if option not in _FETCH_OPTIONS:
                raise ValueError(f"{option} is not audited; pin its requirements in this file")
            continue
        match = _EXACT_PIN.match(line)
        if match is None:
            raise ValueError(f"not an exact pin: {line.split()[0]!r}")
        pins.append(_pypi_pin(source, match[1], match[2]))
    return pins


def cargo_lock_pins(text: str, source: str) -> list[Pin]:
    """Every fetched crate in a ``Cargo.lock``.

    A crate with a ``source`` (``registry+``, ``sparse+`` or ``git+``) is
    audited by name and version; a path or workspace crate has none.
    """
    return [
        Pin(source, "crates.io", pkg["name"], pkg["version"])
        for pkg in _package_tables(text)
        if pkg.get("source")
    ]


def package_lock_pins(text: str, source: str) -> list[Pin]:
    """Every installed package in an npm ``package-lock.json`` (lockfile v2 and v3).

    Lockfile v1 keeps its pins under ``dependencies`` and has no ``packages``
    table; it raises rather than parse as an empty lockfile.
    """
    lock = json.loads(text)
    if lock.get("lockfileVersion") not in (2, 3):
        raise ValueError(f"lockfileVersion {lock.get('lockfileVersion')!r}, need 2 or 3")
    pins = []
    for path, meta in lock["packages"].items():
        # The root project ("") and workspace folders are not under node_modules/;
        # a link entry points at one of those and carries no version of its own.
        if "node_modules/" not in path or meta.get("link"):
            continue
        # An alias (``npm install alias@npm:lodash``) is installed under the
        # alias and records the registry name in ``name``; advisories use that.
        name = meta.get("name") or path.rpartition("node_modules/")[2]
        pins.append(Pin(source, "npm", name, meta["version"]))
    return pins


#: A pip requirements file, wherever it is tracked: anything under a
#: ``requirements/`` directory, or named ``requirements*.txt``.
REQUIREMENTS_FILE = re.compile(r"(^|/)requirements(/.+|[^/]*)\.txt$")

#: Lockfile basename -> its parser. Requirements files are matched by
#: :data:`REQUIREMENTS_FILE` in :func:`collect`.
PARSERS: dict[str, Callable[[str, str], list[Pin]]] = {
    "uv.lock": uv_lock_pins,
    "Cargo.lock": cargo_lock_pins,
    "package-lock.json": package_lock_pins,
    "npm-shrinkwrap.json": package_lock_pins,
}

#: Lockfiles this gate has no parser for. Tracking one fails the run until a
#: parser is added: skipping it would pass a file nobody audited.
UNSUPPORTED = frozenset(
    {
        "poetry.lock",
        "Pipfile.lock",
        "pdm.lock",
        "pylock.toml",
        "conda-lock.yml",
        "yarn.lock",
        "pnpm-lock.yaml",
        "bun.lock",
        "bun.lockb",
        "deno.lock",
        "go.sum",
        "Gemfile.lock",
        "composer.lock",
        "packages.lock.json",
        "gradle.lockfile",
    }
)


def tracked_files(root: Path) -> list[str]:
    """Paths git tracks under ``root``; vendored and build trees are not tracked.

    ``-z`` keeps a path with a non-ASCII character or a quote verbatim; without
    it git quotes and escapes the path, and a lockfile in it matches no parser.
    """
    # S603: fixed argv, no shell. S607: git from PATH, as every lane has it.
    out = subprocess.run(  # noqa: S603
        ["git", "-C", str(root), "ls-files", "-z"],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    )
    return [path for path in out.stdout.split("\0") if path]


def collect(root: Path, files: Iterable[str]) -> list[Pin]:
    """Every pin in every lockfile among ``files`` (paths relative to ``root``).

    Raises ``ValueError`` naming the file when one cannot be read or parsed;
    the parsers leave the file name to this function.
    """
    pins: list[Pin] = []
    for rel in sorted(files):
        name = rel.rpartition("/")[2]
        if name in UNSUPPORTED:
            raise ValueError(f"{rel}: no parser for this lockfile; add one to PARSERS")
        parser = PARSERS.get(name)
        if parser is None and REQUIREMENTS_FILE.search(rel):
            parser = requirements_pins
        if parser is None:
            continue
        try:
            pins += parser(_read(root / rel), rel)
        except CANNOT_RUN as exc:
            raise ValueError(f"{rel}: {exc!r}") from exc
    return pins


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _http(method: str, url: str, body: dict[str, Any] | None) -> dict[str, Any]:
    """One OSV request, retried on a dropped connection, a cut-off body, a 429 or a 5xx.

    The last failure is raised, and :func:`main` turns it into exit 2.
    """
    data = None if body is None else json.dumps(body).encode()
    for attempt in range(1, ATTEMPTS + 1):
        request = urllib.request.Request(  # noqa: S310 - built from the https OSV_API constant
            url, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - as above
                decoded: dict[str, Any] = json.load(response)
        except urllib.error.HTTPError as exc:
            if attempt == ATTEMPTS or (exc.code < 500 and exc.code != 429):
                raise
        except (OSError, http.client.HTTPException, json.JSONDecodeError):
            # JSONDecodeError: a body cut off by a connection that closed
            # cleanly reads as complete and fails only when it is decoded.
            if attempt == ATTEMPTS:
                raise
        else:
            return decoded
        time.sleep(2 * attempt)
    raise OSError(f"ATTEMPTS is {ATTEMPTS}: no request was made")


def _advisory_ids(pins: list[Pin], transport: Transport) -> dict[Pin, list[str]]:
    """Advisory ids per pin, following OSV's per-query pagination."""
    hits: dict[Pin, list[str]] = {}
    pending: list[tuple[Pin, str | None]] = [(pin, None) for pin in dict.fromkeys(pins)]
    while pending:
        batch, pending = pending[:BATCH], pending[BATCH:]
        queries = []
        for pin, token in batch:
            query: dict[str, Any] = {
                "package": {"ecosystem": pin.ecosystem, "name": pin.name},
                "version": pin.version,
            }
            if token:
                query["page_token"] = token
            queries.append(query)
        results = transport("POST", f"{OSV_API}/querybatch", {"queries": queries})["results"]
        if len(results) != len(batch):
            raise ValueError(f"OSV answered {len(results)} of {len(batch)} queries")
        for (pin, _), result in zip(batch, results, strict=True):
            hits.setdefault(pin, []).extend(vuln["id"] for vuln in result.get("vulns", []))
            if result.get("next_page_token"):
                pending.append((pin, result["next_page_token"]))
    return {pin: ids for pin, ids in hits.items() if ids}


def _fixed_versions(record: dict[str, Any], pin: Pin) -> tuple[str, ...]:
    """The released versions the advisory names as fixed, for ``pin``'s package.

    Only release ranges count. A ``GIT`` range names the fix *commit*, which
    exists upstream before any release carries it: PYSEC-2026-4406 gained one
    while orjson's newest release was still affected, and reading it as a fix
    told the gate to demand an upgrade that did not exist (and told the
    acceptances ledger to expire an acceptance nothing could replace). A pin
    can only move to a release, so only a release is a fix here.
    """
    fixed = {
        event["fixed"]
        for affected in record.get("affected", [])
        if affected.get("package", {}).get("name", "").lower() == pin.name.lower()
        for rng in affected.get("ranges", [])
        if rng.get("type") != "GIT"
        for event in rng.get("events", [])
        if "fixed" in event
    }
    return tuple(sorted(fixed))


def audit(pins: list[Pin], transport: Transport = _http) -> list[Finding]:
    """Every advisory that is in force against ``pins``; a withdrawn advisory is not."""
    findings: list[Finding] = []
    records: dict[str, dict[str, Any]] = {}
    for pin, ids in sorted(
        _advisory_ids(pins, transport).items(), key=lambda kv: (kv[0].source, kv[0].name)
    ):
        for advisory in sorted(set(ids)):
            if advisory not in records:
                records[advisory] = transport("GET", f"{OSV_API}/vulns/{advisory}", None)
            record = records[advisory]
            if record.get("withdrawn"):
                continue
            summary = str(record.get("summary") or "").strip()
            findings.append(Finding(pin, advisory, summary, _fixed_versions(record, pin)))
    return findings


def main(argv: list[str] | None = None) -> int:
    """Audit the repository's lockfiles; 0 clean, 1 advisories found, 2 audit could not run."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO, help="repository root")
    args = parser.parse_args(argv)

    try:
        pins = collect(args.root, tracked_files(args.root))
    except CANNOT_RUN as exc:
        print(f"check_lockfile_advisories: cannot read the lockfiles: {exc}", file=sys.stderr)
        return 2
    sources = sorted({pin.source for pin in pins})
    if not pins:
        print("check_lockfile_advisories: no lockfile found; refusing to pass", file=sys.stderr)
        return 2
    try:
        acceptances = load_acceptances(args.root)
    except CANNOT_RUN as exc:
        print(f"check_lockfile_advisories: cannot read the acceptances: {exc}", file=sys.stderr)
        return 2
    try:
        findings = audit(pins, _http)
    except CANNOT_RUN as exc:
        print(f"check_lockfile_advisories: OSV lookup failed: {exc!r}", file=sys.stderr)
        return 2

    today = datetime.datetime.now(datetime.UTC).date()
    accepted, failing, unused = apply_acceptances(findings, acceptances, today)
    for item, entry in accepted:
        where = f"{item.pin.source}: {item.pin.name} {item.pin.version}"
        print(
            f"::warning file={item.pin.source}::{where} — {item.advisory} accepted "
            f"until {entry.expires}: {entry.reason}"
        )
    if failing or unused:
        for item, because in failing:
            fix = f"fixed in {', '.join(item.fixed)}" if item.fixed else "no fixed release listed"
            where = f"{item.pin.source}: {item.pin.name} {item.pin.version}"
            print(f"::error file={item.pin.source}::{where} — {item.advisory} ({fix}){because}")
            if item.summary:
                print(f"    {item.summary}")
        for entry in unused:
            print(
                f"::error file={ACCEPTANCES_FILE}::{entry.advisory} against "
                f"{entry.package} {entry.version} matches no current finding: remove the entry"
            )
        print(
            f"\n{len(failing)} advisory finding(s) in "
            f"{len({f.pin for f, _ in failing})} pin(s); {len(unused)} stale acceptance(s)."
        )
        return 1
    print(
        f"check_lockfile_advisories: no unaccepted advisory in {len(pins)} pins "
        f"across {len(sources)} lockfiles ({', '.join(sources)}); "
        f"{len(accepted)} finding(s) accepted by {ACCEPTANCES_FILE}."
        if accepted
        else f"check_lockfile_advisories: no known advisory in {len(pins)} pins "
        f"across {len(sources)} lockfiles ({', '.join(sources)})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

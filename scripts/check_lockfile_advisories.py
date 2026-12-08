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

Usage::

    python scripts/check_lockfile_advisories.py
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import subprocess
import sys
import tomllib
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
OSV_API = "https://api.osv.dev/v1"
#: OSV accepts at most 1000 queries per batch request.
BATCH = 500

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


@dataclass(frozen=True)
class Finding:
    """An advisory that applies to a pin."""

    pin: Pin
    advisory: str
    summary: str
    fixed: tuple[str, ...]


def uv_lock_pins(text: str, source: str) -> list[Pin]:
    """Every registry package in a ``uv.lock``, across all of its forks."""
    return [
        Pin(source, "PyPI", pkg["name"], pkg["version"])
        for pkg in tomllib.loads(text).get("package", [])
        if "version" in pkg and "registry" in pkg.get("source", {})
    ]


def requirements_pins(text: str, source: str) -> list[Pin]:
    """Every ``name==version`` line of a compiled requirements file.

    A local version label (``2.14.0+cpu``) is dropped: advisories are filed
    against the public release it was built from.
    """
    found = re.findall(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)", text, re.MULTILINE)
    return [Pin(source, "PyPI", name, version.split("+")[0]) for name, version in found]


def cargo_lock_pins(text: str, source: str) -> list[Pin]:
    """Every crates.io package in a ``Cargo.lock`` (path and git crates have no advisories)."""
    return [
        Pin(source, "crates.io", pkg["name"], pkg["version"])
        for pkg in tomllib.loads(text).get("package", [])
        if str(pkg.get("source", "")).startswith("registry+")
    ]


def package_lock_pins(text: str, source: str) -> list[Pin]:
    """Every installed package in an npm ``package-lock.json`` (lockfile v2 and v3)."""
    pins = []
    for path, meta in json.loads(text).get("packages", {}).items():
        # ``meta.get`` first: an entry that is not an object raises here rather
        # than being skipped by a substring test against a string.
        if path and not meta.get("link") and "version" in meta:
            pins.append(Pin(source, "npm", path.rpartition("node_modules/")[2], meta["version"]))
    return pins


#: Lockfile basename (or suffix under ``requirements/``) -> its parser.
PARSERS: dict[str, Callable[[str, str], list[Pin]]] = {
    "uv.lock": uv_lock_pins,
    "Cargo.lock": cargo_lock_pins,
    "package-lock.json": package_lock_pins,
}


def tracked_files(root: Path) -> list[str]:
    """Paths git tracks under ``root``; vendored and build trees are not tracked."""
    out = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["git", "-C", str(root), "ls-files"],  # noqa: S607 - git from PATH, as every lane has it
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.splitlines()


def collect(root: Path, files: Iterable[str]) -> list[Pin]:
    """Every pin in every lockfile among ``files`` (paths relative to ``root``)."""
    pins: list[Pin] = []
    for rel in sorted(files):
        name = rel.rpartition("/")[2]
        if name in PARSERS:
            pins += PARSERS[name](_read(root / rel), rel)
        elif rel.startswith("requirements/") and name.endswith(".txt"):
            pins += requirements_pins(_read(root / rel), rel)
    return pins


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _http(method: str, url: str, body: dict[str, Any] | None) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(  # noqa: S310 - url is built from the https OSV_API constant
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - as above
        decoded: dict[str, Any] = json.load(response)
    return decoded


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
    fixed = {
        event["fixed"]
        for affected in record.get("affected", [])
        if affected.get("package", {}).get("name", "").lower() == pin.name.lower()
        for rng in affected.get("ranges", [])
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
        print(f"check_lockfile_advisories: cannot read the lockfiles: {exc!r}", file=sys.stderr)
        return 2
    sources = sorted({pin.source for pin in pins})
    if not pins:
        print("check_lockfile_advisories: no lockfile found; refusing to pass", file=sys.stderr)
        return 2
    try:
        findings = audit(pins, _http)
    except CANNOT_RUN as exc:
        print(f"check_lockfile_advisories: OSV lookup failed: {exc!r}", file=sys.stderr)
        return 2

    if findings:
        for item in findings:
            fix = f"fixed in {', '.join(item.fixed)}" if item.fixed else "no fixed release listed"
            where = f"{item.pin.source}: {item.pin.name} {item.pin.version}"
            print(f"::error file={item.pin.source}::{where} — {item.advisory} ({fix})")
            if item.summary:
                print(f"    {item.summary}")
        print(f"\n{len(findings)} advisory finding(s) in {len({f.pin for f in findings})} pin(s).")
        return 1
    print(
        f"check_lockfile_advisories: no known advisory in {len(pins)} pins "
        f"across {len(sources)} lockfiles ({', '.join(sources)})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

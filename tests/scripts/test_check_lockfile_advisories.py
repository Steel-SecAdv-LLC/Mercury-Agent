# Copyright (C) 2025 Steel Security Advisors LLC
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The lockfile advisory gate, without the network.

``scripts/check_lockfile_advisories.py`` asks OSV about every pin in every
tracked lockfile. OpenSSF Scorecard reported two ``serde_json`` advisories in
``rust_crypto/Cargo.lock`` on ``main`` (2026-12-08) that no lane audited and
no Dependabot entry could update. These tests pin the gate's parsing, its
fail-closed behaviour, its wiring into the Security workflow, and the two
fixes that close the Rust gap.
"""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from packaging.version import Version

if TYPE_CHECKING:
    from types import ModuleType

REPO = Path(__file__).resolve().parents[2]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gate = _load("check_lockfile_advisories")

UV_LOCK = """
version = 1

[[package]]
name = "filelock"
version = "4.2.6"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "mercury-agent"
version = "3.1.0"
source = { editable = "." }

[[package]]
name = "workspace-member"
source = { virtual = "packages/member" }
"""

UV_LOCK_FETCHED_ELSEWHERE = """
[[package]]
name = "from-git"
version = "5.0.0"
source = { git = "https://example.invalid/r.git?rev=702e253#702e253" }

[[package]]
name = "from-url"
version = "1.2.3"
source = { url = "https://example.invalid/from_url-1.2.3-py3-none-any.whl" }
"""

CARGO_LOCK = """
version = 4

[[package]]
name = "mercury_crypto"
version = "0.1.0"

[[package]]
name = "serde_json"
version = "1.0.150"
source = "registry+https://github.com/rust-lang/crates.io-index"
"""

PACKAGE_LOCK = json.dumps(
    {
        "lockfileVersion": 3,
        "packages": {
            "": {"name": "browser-tests", "version": "1.0.0"},
            "node_modules/playwright": {"version": "1.65.2"},
            "node_modules/playwright/node_modules/@scope/inner": {"version": "2.0.0"},
            "node_modules/alias": {"name": "lodash", "version": "4.17.20"},
            "node_modules/linked": {"link": True, "resolved": "packages/local"},
            "packages/local": {"name": "local", "version": "0.0.1"},
        },
    }
)

REQUIREMENTS = """\
--index-url https://pypi.org/simple
filelock==4.3.3 \\
    --hash=sha256:91d2427a74e2a5e78a1c94fc348dc8803b5f3f64dc5d6e6bab10bad29278650f
torch==2.14.0+cpu \\
    --hash=sha256:0000000000000000000000000000000000000000000000000000000000000000
uvicorn==0.56.0 ; sys_platform != 'emscripten' \\
    --hash=sha256:1111111111111111111111111111111111111111111111111111111111111111
# setuptools==1.0 is a comment, not a pin
"""


def test_uv_lock_takes_registry_packages_and_skips_the_workspace() -> None:
    assert gate.uv_lock_pins(UV_LOCK, "uv.lock") == [
        gate.Pin("uv.lock", "PyPI", "filelock", "4.2.6")
    ]


def test_uv_lock_takes_a_package_fetched_from_git_or_a_url() -> None:
    """A release fetched from somewhere other than an index is still that release."""
    pins = gate.uv_lock_pins(UV_LOCK + UV_LOCK_FETCHED_ELSEWHERE, "uv.lock")
    assert [(p.name, p.version) for p in pins] == [
        ("filelock", "4.2.6"),
        ("from-git", "5.0.0"),
        ("from-url", "1.2.3"),
    ]


@pytest.mark.parametrize(("name", "version"), [("", "1.0"), ("x", ""), ("x", " "), ("x", 1)])
def test_a_pin_needs_a_name_and_a_version(name: Any, version: Any) -> None:
    """OSV answers an empty or non-string version with no match, which reads as clean."""
    with pytest.raises(ValueError, match="not a non-empty string"):
        gate.Pin("uv.lock", "PyPI", name, version)


def test_requirements_strip_local_labels_markers_and_hashes() -> None:
    pins = gate.requirements_pins(REQUIREMENTS, "requirements/ci/x.txt")
    assert [(p.name, p.version) for p in pins] == [
        ("filelock", "4.3.3"),
        ("torch", "2.14.0"),
        ("uvicorn", "0.56.0"),
    ]
    assert {p.ecosystem for p in pins} == {"PyPI"}


def test_pypi_names_are_normalised_and_local_labels_dropped_in_both_formats() -> None:
    lock = UV_LOCK.replace('"filelock"', '"File_Lock"').replace('"4.2.6"', '"4.2.6+cpu"')
    assert gate.uv_lock_pins(lock, "uv.lock") == [gate.Pin("uv.lock", "PyPI", "file-lock", "4.2.6")]
    assert gate.requirements_pins("Flask_Cors==6.0.0+local\n", "r.txt") == [
        gate.Pin("r.txt", "PyPI", "flask-cors", "6.0.0")
    ]


def test_requirements_take_a_pin_with_extras() -> None:
    pins = gate.requirements_pins("uvicorn[standard]==0.56.0\n", "requirements/ci/x.txt")
    assert [(p.name, p.version) for p in pins] == [("uvicorn", "0.56.0")]


@pytest.mark.parametrize(
    "line",
    ["filelock>=4.3.0", "filelock==4.*", "filelock", "filelock @ https://example.invalid/f.whl"],
)
def test_requirements_refuse_what_they_cannot_audit(line: str) -> None:
    """A range, a wildcard, a bare name or a URL names no version to look up."""
    with pytest.raises(ValueError, match="not an exact pin"):
        gate.requirements_pins(f"uv==0.13.12\n{line}\n", "requirements/ci/x.txt")


@pytest.mark.parametrize(
    "line",
    [
        "-r locked-pins.txt",
        "--requirement locked-pins.txt",
        "--requirement=locked-pins.txt",
        "-c constraints.txt",
        "--constraint constraints.txt",
        "-e .",
        "--editable ./vendored",
        "--some-future-option",
    ],
)
def test_requirements_refuse_an_include_or_an_option_they_do_not_know(line: str) -> None:
    """``-r``, ``-c`` and ``-e`` bring in requirements this file does not list."""
    with pytest.raises(ValueError, match="is not audited"):
        gate.requirements_pins(f"uv==0.13.12\n{line}\n", "requirements.txt")


@pytest.mark.parametrize(
    "line",
    [
        "-i https://pypi.org/simple",
        "--index-url=https://pypi.org/simple",
        "--extra-index-url https://download.pytorch.org/whl/cpu",
        "--find-links ./wheels",
        "--only-binary :all:",
        "--require-hashes",
    ],
)
def test_requirements_accept_an_option_that_only_says_where_to_fetch(line: str) -> None:
    pins = gate.requirements_pins(f"{line}\nuv==0.13.12\n", "requirements.txt")
    assert [(p.name, p.version) for p in pins] == [("uv", "0.13.12")]


def test_cargo_lock_skips_the_path_crate() -> None:
    assert gate.cargo_lock_pins(CARGO_LOCK, "rust_crypto/Cargo.lock") == [
        gate.Pin("rust_crypto/Cargo.lock", "crates.io", "serde_json", "1.0.150")
    ]


def test_package_lock_names_nested_and_scoped_packages() -> None:
    pins = gate.package_lock_pins(PACKAGE_LOCK, "package-lock.json")
    assert [(p.name, p.version) for p in pins] == [
        ("playwright", "1.65.2"),
        ("@scope/inner", "2.0.0"),
        # Installed as ``alias``; the registry package, and the advisory, is lodash.
        ("lodash", "4.17.20"),
    ]


@pytest.mark.parametrize(
    "crate_source",
    ["sparse+https://index.crates.io/", "git+https://example.invalid/serde.git#0123abc"],
)
def test_cargo_lock_takes_a_sparse_registry_or_git_crate(crate_source: str) -> None:
    lock = CARGO_LOCK.replace("registry+https://github.com/rust-lang/crates.io-index", crate_source)
    assert [p.name for p in gate.cargo_lock_pins(lock, "Cargo.lock")] == ["serde_json"]


def test_package_lock_v1_is_refused_not_read_as_empty() -> None:
    """v1 keeps its pins under ``dependencies``; there is no ``packages`` table."""
    v1 = json.dumps({"lockfileVersion": 1, "dependencies": {"playwright": {"version": "1.0.0"}}})
    with pytest.raises(ValueError, match="lockfileVersion 1"):
        gate.package_lock_pins(v1, "package-lock.json")


@pytest.mark.parametrize("name", sorted(gate.UNSUPPORTED))
def test_collect_refuses_a_lockfile_it_has_no_parser_for(name: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no parser"):
        gate.collect(tmp_path, [f"services/api/{name}"])


def test_collect_names_the_file_it_could_not_parse(tmp_path: Path) -> None:
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"^uv\.lock: .*no \[\[package\]\] table"):
        gate.collect(tmp_path, ["uv.lock"])


def test_collect_dispatches_on_the_file_name(tmp_path: Path) -> None:
    files = {
        "uv.lock": UV_LOCK,
        "rust_crypto/Cargo.lock": CARGO_LOCK,
        "tests/api/browser/package-lock.json": PACKAGE_LOCK,
        "requirements/ci/torch-cpu.txt": REQUIREMENTS,
        "docs/notes.txt": "filelock==4.2.4\n",
        "docs/requirements.txt": "sphinx==9.0.0\n",
        "services/api/requirements/prod.txt": "uvicorn==0.56.0\n",
        "requirements-dev.txt": "pytest==9.0.0\n",
        "README.md": "serde_json==1.0.150\n",
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    pins = gate.collect(tmp_path, files)
    assert {p.source for p in pins} == {
        "uv.lock",
        "rust_crypto/Cargo.lock",
        "tests/api/browser/package-lock.json",
        "requirements/ci/torch-cpu.txt",
        "docs/requirements.txt",
        "services/api/requirements/prod.txt",
        "requirements-dev.txt",
    }


class _Osv:
    """A scripted OSV: advisory ids per ``(name, version)`` and records per id."""

    def __init__(
        self, hits: dict[tuple[str, str], list[str]], records: dict[str, dict[str, Any]]
    ) -> None:
        self.hits = hits
        self.records = records
        self.calls: list[tuple[str, str]] = []
        self.queried: list[tuple[str, str]] = []

    def __call__(self, method: str, url: str, body: dict[str, Any] | None) -> dict[str, Any]:
        self.calls.append((method, url))
        if method == "GET":
            return self.records[url.rsplit("/", 1)[1]]
        assert body is not None
        results: list[dict[str, Any]] = []
        for query in body["queries"]:
            key = (query["package"]["name"], query["version"])
            self.queried.append(key)
            ids = self.hits.get(key, [])
            if query.get("page_token") == "next":
                results.append({"vulns": [{"id": i} for i in ids[1:]]})
            elif len(ids) > 1:
                results.append({"vulns": [{"id": ids[0]}], "next_page_token": "next"})
            else:
                results.append({"vulns": [{"id": i} for i in ids]} if ids else {})
        return {"results": results}


def _record(name: str, fixed: str, **extra: Any) -> dict[str, Any]:
    return {
        "summary": f"{name} advisory",
        "affected": [
            {
                "package": {"name": name},
                "ranges": [{"events": [{"introduced": "0"}, {"fixed": fixed}]}],
            }
        ],
        **extra,
    }


def test_audit_reports_the_advisory_and_its_fix_and_follows_pagination() -> None:
    serde = gate.Pin("rust_crypto/Cargo.lock", "crates.io", "serde_json", "1.0.150")
    clean = gate.Pin("uv.lock", "PyPI", "filelock", "4.3.3")
    osv = _Osv(
        {("serde_json", "1.0.150"): ["RUSTSEC-2026-0649", "RUSTSEC-2026-0650"]},
        {
            "RUSTSEC-2026-0649": _record("serde_json", "1.0.157"),
            "RUSTSEC-2026-0650": _record("serde_json", "1.0.157"),
        },
    )
    findings = gate.audit([serde, clean, serde], osv)
    assert [(f.pin, f.advisory, f.fixed) for f in findings] == [
        (serde, "RUSTSEC-2026-0649", ("1.0.157",)),
        (serde, "RUSTSEC-2026-0650", ("1.0.157",)),
    ]
    # A pin listed twice is asked about once, plus one follow-up page.
    assert osv.queried.count(("serde_json", "1.0.150")) == 2
    assert osv.queried.count(("filelock", "4.3.3")) == 1


def test_a_withdrawn_advisory_is_not_a_finding() -> None:
    pin = gate.Pin("uv.lock", "PyPI", "filelock", "4.3.3")
    osv = _Osv(
        {("filelock", "4.3.3"): ["GHSA-withdrawn"]},
        {"GHSA-withdrawn": _record("filelock", "4.3.4", withdrawn="2026-12-01T00:00:00Z")},
    )
    assert gate.audit([pin], osv) == []


def test_a_short_answer_from_osv_is_an_error_not_a_pass() -> None:
    pin = gate.Pin("uv.lock", "PyPI", "filelock", "4.3.3")
    with pytest.raises(ValueError, match="0 of 1"):
        gate.audit([pin], lambda *_: {"results": []})


class _Response(io.BytesIO):
    """What ``urlopen`` returns: a readable body that is its own context manager."""


def _urlopen(outcomes: list[Any], calls: list[str]) -> Any:
    def fake(request: urllib.request.Request, timeout: float) -> _Response:
        calls.append(request.full_url)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, bytes):
            return _Response(outcome)
        return _Response(json.dumps(outcome).encode())

    return fake


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.osv.dev", code, "status", Message(), None)


@pytest.mark.parametrize(
    "transient",
    [
        ConnectionResetError("reset"),
        http.client.IncompleteRead(b"{"),
        _http_error(503),
        _http_error(429),
        b'{"results": [',
    ],
    ids=["reset", "incomplete-read", "503", "429", "body-cut-off-cleanly"],
)
def test_a_request_is_retried_past_a_transient_failure(
    transient: Exception | bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(gate.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        gate.urllib.request, "urlopen", _urlopen([transient, transient, {"results": []}], calls)
    )
    assert gate._http("GET", "https://api.osv.dev/v1/x", None) == {"results": []}
    assert len(calls) == gate.ATTEMPTS == 3


def test_a_request_gives_up_after_the_last_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(gate.time, "sleep", lambda _seconds: None)
    failures = [ConnectionResetError("reset") for _ in range(gate.ATTEMPTS + 1)]
    monkeypatch.setattr(gate.urllib.request, "urlopen", _urlopen(failures, calls))
    with pytest.raises(ConnectionResetError):
        gate._http("GET", "https://api.osv.dev/v1/x", None)
    assert len(calls) == gate.ATTEMPTS


def test_a_client_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 400 is the gate's own bad query; asking again cannot change the answer."""
    calls: list[str] = []
    monkeypatch.setattr(gate.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(gate.urllib.request, "urlopen", _urlopen([_http_error(400)], calls))
    with pytest.raises(urllib.error.HTTPError):
        gate._http("POST", "https://api.osv.dev/v1/querybatch", {"queries": []})
    assert len(calls) == 1


def _repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "rust_crypto").mkdir()
    (tmp_path / "rust_crypto" / "Cargo.lock").write_text(CARGO_LOCK, encoding="utf-8")
    monkeypatch.setattr(gate, "tracked_files", lambda _root: ["rust_crypto/Cargo.lock"])
    return tmp_path


def test_main_fails_on_a_finding_and_names_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _repo(tmp_path, monkeypatch)
    osv = _Osv(
        {("serde_json", "1.0.150"): ["RUSTSEC-2026-0649"]},
        {"RUSTSEC-2026-0649": _record("serde_json", "1.0.157")},
    )
    monkeypatch.setattr(gate, "_http", osv)
    assert gate.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "::error file=rust_crypto/Cargo.lock::" in out
    assert "serde_json 1.0.150" in out and "RUSTSEC-2026-0649" in out and "1.0.157" in out


def test_main_passes_when_osv_knows_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _repo(tmp_path, monkeypatch)
    monkeypatch.setattr(gate, "_http", _Osv({}, {}))
    assert gate.main(["--root", str(root)]) == 0
    assert "no known advisory in 1 pins" in capsys.readouterr().out


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("no route to api.osv.dev"),
        ConnectionResetError("reset while the response body was read"),
        TimeoutError("read timed out"),
        http.client.IncompleteRead(b"{"),
        json.JSONDecodeError("truncated", "{", 1),
    ],
    ids=lambda exc: type(exc).__name__,
)
def test_main_fails_closed_when_the_lookup_cannot_run(
    failure: Exception, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exit 2, never a traceback: Python's own exit code for one is 1, a finding."""
    root = _repo(tmp_path, monkeypatch)

    def down(*_: object) -> dict[str, Any]:
        raise failure

    monkeypatch.setattr(gate, "_http", down)
    assert gate.main(["--root", str(root)]) == 2


@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"results": None},
        {"results": ["not an object"]},
        {"results": [{"vulns": [{"no": "id"}]}]},
    ],
    ids=["no-results", "null-results", "non-object-result", "advisory-without-id"],
)
def test_main_fails_closed_on_an_answer_that_is_not_osvs_shape(
    answer: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(tmp_path, monkeypatch)
    monkeypatch.setattr(gate, "_http", lambda *_: answer)
    assert gate.main(["--root", str(root)]) == 2


_REGISTRY = 'source = { registry = "https://pypi.org/simple" }'


@pytest.mark.parametrize(
    ("rel", "content"),
    [
        ("uv.lock", "[[package]\nname = "),
        ("uv.lock", "version = 1\n"),
        ("uv.lock", f'[[package]]\nversion = "1.0"\n{_REGISTRY}\n'),
        ("uv.lock", f'[[package]]\nname = "filelock"\n{_REGISTRY}\n'),
        ("uv.lock", '[[package]]\nname = "filelock"\nversion = "4.2.6"\n'),
        ("services/Cargo.lock", 'package = "not a table"\n'),
        ("services/Cargo.lock", "version = 4\n"),
        ("package-lock.json", '{"packages": '),
        ("package-lock.json", '{"lockfileVersion": 1, "dependencies": {"x": {"version": "1"}}}'),
        ("package-lock.json", '{"lockfileVersion": 3}'),
        ("package-lock.json", '{"lockfileVersion": 3, "packages": ["not", "a", "mapping"]}'),
        ("package-lock.json", '{"lockfileVersion": 3, "packages": {"node_modules/x": "1.0.0"}}'),
        ("package-lock.json", '{"lockfileVersion": 3, "packages": {"node_modules/x": {}}}'),
        ("requirements/ci/audit.txt", "filelock>=4.3.0\n"),
        ("requirements.txt", "uv==0.13.12\n-r locked-pins.txt\n"),
        ("uv.lock", f'[[package]]\nname = "filelock"\nversion = ""\n{_REGISTRY}\n'),
        ("requirements/ci/audit.txt", None),
        ("yarn.lock", "# yarn lockfile v1\n"),
    ],
    ids=[
        "uv-bad-toml",
        "uv-no-package-table",
        "uv-registry-entry-without-name",
        "uv-registry-entry-without-version",
        "uv-entry-without-source",
        "cargo-package-not-a-table",
        "cargo-no-package-table",
        "npm-bad-json",
        "npm-lockfile-v1",
        "npm-no-packages-table",
        "npm-packages-not-a-mapping",
        "npm-entry-not-an-object",
        "npm-entry-without-version",
        "requirements-range-not-a-pin",
        "requirements-include-not-followed",
        "uv-registry-entry-with-empty-version",
        "tracked-but-missing",
        "unsupported-lockfile-kind",
    ],
)
def test_main_fails_closed_on_a_lockfile_it_cannot_read(
    rel: str,
    content: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One unreadable lockfile is an audit that did not run (2).

    A valid ``Cargo.lock`` sits beside it and OSV knows nothing, so a parser
    that skipped the bad file or the bad entry would exit 0 here.
    """
    root = _repo(tmp_path, monkeypatch)
    if content is not None:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(content, encoding="utf-8")
    monkeypatch.setattr(gate, "tracked_files", lambda _root: ["rust_crypto/Cargo.lock", rel])
    monkeypatch.setattr(gate, "_http", _Osv({}, {}))
    assert gate.main(["--root", str(root)]) == 2
    assert f"cannot read the lockfiles: {rel}: " in capsys.readouterr().err


def test_tracked_files_keeps_a_path_git_would_quote(tmp_path: Path) -> None:
    """Without ``-z`` git prints this path quoted and escaped, and no parser matches it."""
    rel = "straße/uv.lock"
    (tmp_path / rel).parent.mkdir()
    (tmp_path / rel).write_text(UV_LOCK, encoding="utf-8")
    for argv in (["init", "-q"], ["add", "."]):
        subprocess.run(["git", "-C", str(tmp_path), *argv], check=True)
    assert gate.tracked_files(tmp_path) == [rel]
    assert [p.name for p in gate.collect(tmp_path, gate.tracked_files(tmp_path))] == ["filelock"]


def test_main_fails_closed_outside_a_git_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``git ls-files`` fails here; the real ``tracked_files`` is not replaced."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert gate.main(["--root", str(tmp_path)]) == 2
    assert "cannot read the lockfiles" in capsys.readouterr().err


def test_main_refuses_to_pass_with_no_lockfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate, "tracked_files", lambda _root: ["README.md"])
    monkeypatch.setattr(gate, "_http", _Osv({}, {}))
    assert gate.main(["--root", str(tmp_path)]) == 2


# --- the accepted-risk ledger -------------------------------------------------


def _record_unfixed(name: str) -> dict[str, Any]:
    """An advisory in force with no fixed release listed."""
    return {
        "summary": f"{name} advisory",
        "affected": [
            {
                "package": {"name": name},
                "ranges": [{"events": [{"introduced": "0"}]}],
            }
        ],
    }


def _ledger_entry(
    advisory: str = "RUSTSEC-2026-0649",
    version: str = "1.0.150",
    expires: str = "9999-01-01",
) -> str:
    return (
        "[[acceptance]]\n"
        f'advisory = "{advisory}"\n'
        'package = "serde_json"\n'
        f'version = "{version}"\n'
        f"expires = {expires}\n"
        'reason = "no fixed release; crate is irreducible"\n'
    )


def test_an_acceptance_quiets_an_unfixed_advisory_until_it_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _repo(tmp_path, monkeypatch)
    (root / gate.ACCEPTANCES_FILE).write_text(_ledger_entry(), encoding="utf-8")
    osv = _Osv(
        {("serde_json", "1.0.150"): ["RUSTSEC-2026-0649"]},
        {"RUSTSEC-2026-0649": _record_unfixed("serde_json")},
    )
    monkeypatch.setattr(gate, "_http", osv)
    assert gate.main(["--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "::warning file=rust_crypto/Cargo.lock::" in out
    assert "accepted until 9999-01-01: no fixed release" in out
    assert "::error" not in out


def test_an_expired_acceptance_fails_the_gate_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _repo(tmp_path, monkeypatch)
    (root / gate.ACCEPTANCES_FILE).write_text(_ledger_entry(expires="2000-01-01"), encoding="utf-8")
    osv = _Osv(
        {("serde_json", "1.0.150"): ["RUSTSEC-2026-0649"]},
        {"RUSTSEC-2026-0649": _record_unfixed("serde_json")},
    )
    monkeypatch.setattr(gate, "_http", osv)
    assert gate.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "acceptance expired 2000-01-01" in out and "::error" in out


def _record_fix_commit_only(name: str) -> dict[str, Any]:
    """An advisory whose only fix is an upstream commit, with no fixed release.

    The shape PYSEC-2026-4406 took on 2026-12-15: a ``GIT`` range carrying the
    fix commit beside an ``ECOSYSTEM`` range that still ends at
    ``last_affected`` — the fix exists in the repository, no release carries
    it, and nothing is installable.
    """
    return {
        "summary": f"{name} advisory",
        "affected": [
            {
                "package": {"name": name},
                "ranges": [
                    {
                        "type": "GIT",
                        "events": [{"introduced": "728c464"}, {"fixed": "506b3fa"}],
                    },
                    {
                        "type": "ECOSYSTEM",
                        "events": [{"introduced": "0"}, {"last_affected": "1.0.150"}],
                    },
                ],
            }
        ],
    }


def test_a_fix_commit_without_a_release_is_not_a_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A pin can only move to a release, so only a release expires an acceptance."""
    root = _repo(tmp_path, monkeypatch)
    (root / gate.ACCEPTANCES_FILE).write_text(_ledger_entry(), encoding="utf-8")
    osv = _Osv(
        {("serde_json", "1.0.150"): ["RUSTSEC-2026-0649"]},
        {"RUSTSEC-2026-0649": _record_fix_commit_only("serde_json")},
    )
    monkeypatch.setattr(gate, "_http", osv)
    assert gate.main(["--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "accepted until 9999-01-01" in out and "::error" not in out
    # Without the acceptance the finding still fails the gate, and its message
    # does not offer the commit as a version to upgrade to.
    (root / gate.ACCEPTANCES_FILE).unlink()
    assert gate.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "no fixed release listed" in out and "506b3fa" not in out


def test_an_acceptance_dies_the_day_a_fix_is_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The ledger is only for the unfixable; a published fix reopens the gate."""
    root = _repo(tmp_path, monkeypatch)
    (root / gate.ACCEPTANCES_FILE).write_text(_ledger_entry(), encoding="utf-8")
    osv = _Osv(
        {("serde_json", "1.0.150"): ["RUSTSEC-2026-0649"]},
        {"RUSTSEC-2026-0649": _record("serde_json", "1.0.157")},
    )
    monkeypatch.setattr(gate, "_http", osv)
    assert gate.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "a fix exists: upgrade and drop the entry" in out and "1.0.157" in out


@pytest.mark.parametrize(
    ("advisory", "version"),
    [("RUSTSEC-2026-0650", "1.0.150"), ("RUSTSEC-2026-0649", "1.0.149")],
    ids=["other-advisory", "other-version"],
)
def test_an_acceptance_is_for_one_advisory_against_one_exact_pin(
    advisory: str,
    version: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A near-miss entry accepts nothing, and is itself named as stale."""
    root = _repo(tmp_path, monkeypatch)
    (root / gate.ACCEPTANCES_FILE).write_text(
        _ledger_entry(advisory=advisory, version=version), encoding="utf-8"
    )
    osv = _Osv(
        {("serde_json", "1.0.150"): ["RUSTSEC-2026-0649"]},
        {"RUSTSEC-2026-0649": _record_unfixed("serde_json")},
    )
    monkeypatch.setattr(gate, "_http", osv)
    assert gate.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "RUSTSEC-2026-0649 (no fixed release listed)" in out
    assert "matches no current finding: remove the entry" in out


def test_a_stale_acceptance_alone_fails_an_otherwise_clean_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The ledger cannot outlive what it accepts: upgrade and entry go together."""
    root = _repo(tmp_path, monkeypatch)
    (root / gate.ACCEPTANCES_FILE).write_text(_ledger_entry(), encoding="utf-8")
    monkeypatch.setattr(gate, "_http", _Osv({}, {}))
    assert gate.main(["--root", str(root)]) == 1
    assert "matches no current finding" in capsys.readouterr().out


@pytest.mark.parametrize(
    "ledger",
    [
        "[[acceptance]\nadvisory = ",
        '[acceptance]\nadvisory = "X-1"\n',
        "[[other]]\nkey = 1\n",
        _ledger_entry().replace("expires = 9999-01-01", "expires = 9999-01-01T00:00:00Z"),
        _ledger_entry().replace("expires", "experies"),
        _ledger_entry() + 'extra = "key"\n',
        _ledger_entry().replace('"serde_json"', '""'),
        _ledger_entry().replace('advisory = "RUSTSEC-2026-0649"\n', ""),
    ],
    ids=[
        "bad-toml",
        "acceptance-not-an-array",
        "unknown-table",
        "expires-a-datetime-not-a-date",
        "misspelt-expires",
        "unknown-key",
        "empty-package",
        "missing-advisory",
    ],
)
def test_a_ledger_that_cannot_be_read_as_written_stops_the_audit(
    ledger: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A malformed entry silently dropped would waive an advisory invisibly (2)."""
    root = _repo(tmp_path, monkeypatch)
    (root / gate.ACCEPTANCES_FILE).write_text(ledger, encoding="utf-8")
    monkeypatch.setattr(gate, "_http", _Osv({}, {}))
    assert gate.main(["--root", str(root)]) == 2
    assert "cannot read the acceptances" in capsys.readouterr().err


def test_the_repository_ledger_parses_and_names_only_pinned_packages() -> None:
    """Every real entry points at a pin a tracked lockfile actually carries."""
    entries = gate.load_acceptances(REPO)
    pinned = {(p.name, p.version) for p in gate.collect(REPO, gate.tracked_files(REPO))}
    for entry in entries:
        assert (entry.package, entry.version) in pinned, (
            f"{entry.advisory}: {entry.package} {entry.version} is no longer pinned; "
            f"remove its entry from {gate.ACCEPTANCES_FILE}"
        )


# --- the live repository -----------------------------------------------------


def test_the_gate_reads_every_lockfile_the_repository_tracks() -> None:
    tracked = gate.tracked_files(REPO)
    sources = {pin.source for pin in gate.collect(REPO, tracked)}
    assert {"uv.lock", "rust_crypto/Cargo.lock", "tests/api/browser/package-lock.json"} <= sources
    compiled = {f"requirements/ci/{p.name}" for p in (REPO / "requirements" / "ci").glob("*.txt")}
    assert compiled and compiled <= sources
    # ``collect`` raised nothing, so no tracked lockfile is of a kind without a parser.
    assert not [path for path in tracked if path.rpartition("/")[2] in gate.UNSUPPORTED]


def test_the_security_lane_runs_the_gate_and_cannot_ignore_it() -> None:
    workflow = yaml.safe_load(
        (REPO / ".github" / "workflows" / "security.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["dependency-scan"]["steps"]
    runs = [s for s in steps if "check_lockfile_advisories.py" in str(s.get("run", ""))]
    assert len(runs) == 1, "Dependency Security Scan must run the lockfile advisory gate"
    assert runs[0]["run"].strip() == "python scripts/check_lockfile_advisories.py"
    assert not runs[0].get("continue-on-error") and "if" not in runs[0]


def test_dependabot_can_update_every_ecosystem_the_gate_audits() -> None:
    config = yaml.safe_load((REPO / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    entries = {(u["package-ecosystem"], u["directory"]) for u in config["updates"]}
    assert {
        ("uv", "/"),
        ("pip", "/requirements/ci"),
        ("cargo", "/rust_crypto"),
        ("npm", "/tests/api/browser"),
    } <= entries


def test_serde_json_stays_at_or_above_its_advisory_fix() -> None:
    """RUSTSEC-2026-0649 and RUSTSEC-2026-0650 are fixed in serde_json 1.0.157."""
    manifest = tomllib.loads((REPO / "rust_crypto" / "Cargo.toml").read_text(encoding="utf-8"))
    assert Version(manifest["dependencies"]["serde_json"]) >= Version("1.0.157")
    lock = tomllib.loads((REPO / "rust_crypto" / "Cargo.lock").read_text(encoding="utf-8"))
    locked = [p["version"] for p in lock["package"] if p["name"] == "serde_json"]
    assert locked and all(Version(v) >= Version("1.0.157") for v in locked), locked

# Copyright (C) 2025 Steel Security Advisors LLC
# SPDX-License-Identifier: AGPL-3.0-or-later
"""``uv.lock`` is the one resolution every uv-managed install path consumes.

The Dockerfile builder, the Code Quality, Type Checking, Core Tests and ML
Tests lanes install with uv; the lockfile must exist, state the project's
Python floor, and be installed with ``--locked`` everywhere so a stale lock is
refused rather than silently re-resolved. The Workflow Hardening lane runs
``uv lock --check`` so the drift is named on the pull request.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
LOCK = REPO / "uv.lock"
CI = REPO / ".github" / "workflows" / "ci.yml"
DOCKERFILE = REPO / "Dockerfile"


def test_lockfile_exists_and_states_the_python_floor() -> None:
    lock = LOCK.read_text(encoding="utf-8")
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    floor = re.search(r'^requires-python = "([^"]+)"', pyproject, re.M)
    assert floor is not None
    assert f'requires-python = "{floor.group(1)}"' in lock
    assert 'name = "mercury-agent-global"' in lock
    # The lock resolves every extra, the git-pinned [pqc] extra included.
    assert "AMA-Cryptography.git" in lock


def test_every_uv_sync_is_locked() -> None:
    for path in (CI, DOCKERFILE):
        text = path.read_text(encoding="utf-8")
        syncs = re.findall(r"uv sync[^\n]*", text)
        assert syncs, path
        for line in syncs:
            assert "--locked" in line, (path, line)


def _dockerfile_uv_pins(dockerfile: str) -> set[str]:
    """The uv versions pinned by the hash-locked files the Dockerfile installs.

    The builder installs uv from ``requirements/ci/uv.txt`` with
    ``pip install --require-hashes`` (Scorecard Pinned-Dependencies), so the
    version lives in that lock file, not in the Dockerfile text.
    """
    pins: set[str] = set()
    for line in re.findall(r"^RUN pip install[^\n]*$", dockerfile, re.M):
        if "--require-hashes" not in line:
            continue
        for rel in re.findall(r"-r /app/(requirements/ci/[\w.-]+\.txt)", line):
            text = (REPO / rel).read_text(encoding="utf-8")
            pins.update(re.findall(r"^uv==(\d+\.\d+\.\d+) ", text, re.M))
    return pins


#: Every workflow that sets up uv. ``requirements/ci/uv.txt`` is the one
#: source of the uv version: the hash-locked compile of ``uv.in`` that the
#: Dockerfile installs with ``--require-hashes``, and the file every
#: ``setup-uv`` step reads through ``version-file``. A Dependabot bump of
#: ``requirements/ci`` therefore moves the Dockerfile and every lane together,
#: with no literal workflow pins to keep in step (the drift that failed
#: ci-tools bumps #442 and #452).
UV_WORKFLOWS = (
    ".github/workflows/ci.yml",
    ".github/workflows/dependabot-replay.yml",
    ".github/workflows/release.yml",
)
UV_TXT = "requirements/ci/uv.txt"


def _setup_uv_blocks(workflow: str) -> list[str]:
    """Each ``astral-sh/setup-uv`` step's ``with:`` block, to its next step."""
    blocks = re.split(r"^\s*- (?:name|uses):", workflow, flags=re.M)
    return [b for b in blocks if "astral-sh/setup-uv@" in b]


def test_every_lane_reads_the_uv_version_from_the_hash_locked_file() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    # uv reaches the image only through a hash-locked requirement file: an
    # unhashed ``uv==`` literal in the Dockerfile would bypass the lock.
    assert not re.search(r"uv==\d", dockerfile), f"install uv from {UV_TXT}"
    docker_versions = _dockerfile_uv_pins(dockerfile)
    assert len(docker_versions) == 1, docker_versions

    # uv.txt is the compile of uv.in; the two name one version together.
    uv_in = (REPO / "requirements/ci/uv.in").read_text(encoding="utf-8")
    in_pin = re.findall(r"^uv==(\d+\.\d+\.\d+)$", uv_in, re.M)
    assert in_pin and set(in_pin) == docker_versions, (in_pin, docker_versions)

    # setup-uv v10 dispatches version-file parsers on the file suffix and
    # reads a ``.txt`` file line by line for ``uv<specifier>`` (its
    # requirements parser; a missing or unparseable file fails the step
    # loudly). Mirror that read so a reshaped uv.txt that the action would
    # no longer parse fails here, on the pull request that reshapes it.
    first = next(
        (
            m
            for line in (REPO / UV_TXT).read_text(encoding="utf-8").split("\n")
            if (m := re.match(r"^uv\s*((?:[=<>~!]+\s*[^\s,]+\s*,?\s*)+)", line.split(";")[0]))
        ),
        None,
    )
    assert first is not None, f"{UV_TXT} holds no uv pin setup-uv could read"
    assert {re.sub(r"\s", "", first.group(1)).removeprefix("==")} == docker_versions

    for rel in UV_WORKFLOWS:
        blocks = _setup_uv_blocks((REPO / rel).read_text(encoding="utf-8"))
        assert blocks, f"{rel}: no setup-uv step"
        for block in blocks:
            assert f"version-file: {UV_TXT}" in block, f"{rel}: a setup-uv step misses it"
            assert not re.search(
                r'^\s+version: "', block, re.M
            ), f"{rel}: a literal uv pin would drift from {UV_TXT}"


def test_hardening_lane_checks_the_lock_and_builder_copies_it() -> None:
    ci = CI.read_text(encoding="utf-8")
    assert "run: uv lock --check" in ci
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    assert re.search(r"^COPY pyproject.toml uv.lock README.md /app/$", dockerfile, re.M)
    # The builder's sync must keep the venv's pip, setuptools, wheel and the
    # uv it installed: the floor upgrade, the AMA build and the final cleanup
    # run through them, and an exact sync may remove anything the lock did not
    # resolve.
    builder_sync = re.search(r"^RUN uv sync[^\n]*$", dockerfile, re.M)
    assert builder_sync is not None and "--inexact" in builder_sync.group(0)
    # uv is build tooling: removed with pip before the venv leaves the builder.
    assert "/opt/venv/bin/python -m pip uninstall -y uv" in dockerfile


def _wheel_fits(filename: str, python_tag: str) -> bool:
    """Whether a wheel file name installs on ``python_tag`` on Linux x86_64."""
    stem = filename[: -len(".whl")]
    py_tags, abi_tag, platform_tag = stem.split("-")[-3:]
    on_linux = platform_tag == "any" or any(
        "x86_64" in part and ("manylinux" in part or part.startswith("linux"))
        for part in platform_tag.split(".")
    )
    if not on_linux:
        return False
    if abi_tag == "abi3":
        return True
    return any(
        tag in {python_tag, "py3", "py2.py3"} or tag.startswith("py3") for tag in py_tags.split(".")
    )


def _installed_on(lock: dict[str, Any], env: dict[str, str]) -> dict[str, dict[str, Any]]:
    """The packages ``uv sync --extra all --extra dev`` installs in ``env``.

    Walks the lock's dependency graph from the project with every extra,
    following only the edges whose markers hold in ``env`` and, for a package
    the lock resolved to several versions, the version whose resolution
    markers hold there.
    """
    from packaging.markers import Marker

    def holds(marker: str | None) -> bool:
        return marker is None or Marker(marker).evaluate(env)

    by_name: dict[str, list[dict[str, Any]]] = {}
    for pkg in lock["package"]:
        by_name.setdefault(pkg["name"], []).append(pkg)

    def resolve(dep: dict[str, Any]) -> dict[str, Any] | None:
        candidates = by_name[dep["name"]]
        if "version" in dep:
            candidates = [c for c in candidates if c["version"] == dep["version"]]
        fitting = [
            c
            for c in candidates
            if not c.get("resolution-markers") or any(holds(m) for m in c["resolution-markers"])
        ]
        return fitting[0] if fitting else None

    root = next(p for p in lock["package"] if p["name"] == "mercury-agent-global")
    reached: dict[str, dict[str, Any]] = {}
    pending: list[tuple[dict[str, Any], frozenset[str]]] = [
        (root, frozenset(root.get("optional-dependencies", {})))
    ]
    seen: set[tuple[str, str, frozenset[str]]] = set()
    while pending:
        pkg, extras = pending.pop()
        key = (pkg["name"], pkg["version"], extras)
        if key in seen:
            continue
        seen.add(key)
        reached[pkg["name"]] = pkg
        edges = list(pkg.get("dependencies", []))
        for extra in extras:
            edges.extend(pkg.get("optional-dependencies", {}).get(extra, []))
        for dep in edges:
            if not holds(dep.get("marker")):
                continue
            target = resolve(dep)
            if target is not None:
                pending.append((target, frozenset(dep.get("extra", []))))
    return reached


def test_every_binary_package_has_a_wheel_for_every_supported_python_on_linux() -> None:
    """A lock that unifies one version across Pythons can pick a release with
    no wheel for the newest one, and ``uv sync`` then builds it from source on
    that lane (h5py 3.14.0 on Python 3.14 failed on the missing HDF5 library
    while 3.16 ships 3.14 wheels). Every package the lock installs on a Linux
    lane that ships binary wheels at all must ship one for that lane's Python."""
    import tomllib

    lock = tomllib.loads(LOCK.read_text(encoding="utf-8"))
    missing: list[str] = []
    for minor in (11, 12, 13, 14):
        env = {
            "python_full_version": f"3.{minor}.0",
            "python_version": f"3.{minor}",
            "sys_platform": "linux",
            "platform_system": "Linux",
            "platform_machine": "x86_64",
            "implementation_name": "cpython",
            "platform_python_implementation": "CPython",
            "os_name": "posix",
        }
        for pkg in _installed_on(lock, env).values():
            names = [w["url"].rsplit("/", 1)[-1] for w in pkg.get("wheels", [])]
            binary = any(re.search(r"-cp3\d+-", n) or "-abi3-" in n for n in names)
            if binary and not any(_wheel_fits(n, f"cp3{minor}") for n in names):
                missing.append(f"{pkg['name']}=={pkg['version']} on Python 3.{minor}")
    assert not missing, "\n".join(missing)


#: Transitive packages held above a security floor, with the advisories the
#: floor closes. Each has a matching ``[tool.uv] constraint-dependencies``
#: entry: nothing in the dependency tables names these packages, so without
#: the constraint a later ``uv lock`` is free to settle below the floor again.
SECURITY_FLOORS: dict[str, tuple[str, tuple[str, ...]]] = {
    "soupsieve": (
        "4.0.0",
        ("GHSA-6655-6qjp-jx7x", "GHSA-7g44-g9rc-x53w", "GHSA-mmhr-3c5m-f64f"),
    ),
}


def test_no_locked_package_is_below_its_security_floor() -> None:
    """Was: soupsieve 2.10 and 3.0.4, each open to an advisory with a fixed release."""
    import tomllib

    from packaging.version import Version

    lock = tomllib.loads(LOCK.read_text(encoding="utf-8"))
    constraints = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"][
        "uv"
    ]["constraint-dependencies"]
    for name, (floor, advisories) in SECURITY_FLOORS.items():
        locked = [p["version"] for p in lock["package"] if p["name"] == name]
        below = [v for v in locked if Version(v) < Version(floor)]
        assert not below, (
            f"uv.lock holds {name} {', '.join(below)}, below {floor}: open to "
            f"{', '.join(advisories)}"
        )
        assert (
            f"{name}>={floor}" in constraints
        ), f"[tool.uv] constraint-dependencies does not hold {name}>={floor}"


def test_the_face_extra_is_not_installed_where_soupsieve_has_no_fixed_release() -> None:
    """soupsieve >= 3 needs Python >= 3.11.5; below it the extra must not pull the chain in."""
    import tomllib

    from packaging.requirements import Requirement

    face = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]["face"]
    for spec in face:
        marker = Requirement(spec).marker
        assert marker is not None, spec
        for version, expected in (("3.11.4", False), ("3.11.5", True), ("3.13.2", True)):
            env = {"python_full_version": version, "python_version": version.rsplit(".", 1)[0]}
            assert marker.evaluate(env) is expected, f"{spec} on Python {version}"

    # The lock agrees: one soupsieve, and it does not install below 3.11.5.
    lock = tomllib.loads(LOCK.read_text(encoding="utf-8"))
    assert len([p for p in lock["package"] if p["name"] == "soupsieve"]) == 1

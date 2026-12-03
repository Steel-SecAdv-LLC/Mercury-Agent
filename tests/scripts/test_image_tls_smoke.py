# Copyright (C) 2025 Steel Security Advisors LLC
# SPDX-License-Identifier: AGPL-3.0-or-later
"""``scripts/image_tls_smoke.py`` proves TLS end to end, and Docker Build runs it.

The image swaps Debian trixie's OpenSSL for Debian's fixed build. The build
proves the package version; nothing ran the built image, so nothing proved the
swapped library still completed a handshake or served the HTTP clients the
image ships. These tests run the script for real on this environment, and hold
the Docker Build wiring: the floor comes from the Dockerfile, every client the
workflow requires is one the image locks, and the image must pass before it is
scanned.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import ssl
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

if TYPE_CHECKING:
    from types import ModuleType

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "image_tls_smoke.py"
_CI = _REPO / ".github" / "workflows" / "ci.yml"
_DOCKERFILE = _REPO / "Dockerfile"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("image_tls_smoke", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _smoke_step() -> tuple[list[str], dict[str, object]]:
    """The docker-build job's step names and its TLS smoke step."""
    job = yaml.safe_load(_CI.read_text(encoding="utf-8"))["jobs"]["docker-build"]
    names = [str(step.get("name", "")) for step in job["steps"]]
    steps = [step for step in job["steps"] if "image_tls_smoke.py" in str(step.get("run", ""))]
    assert len(steps) == 1, "docker-build must run scripts/image_tls_smoke.py exactly once"
    return names, steps[0]


def test_the_smoke_passes_on_this_environment_with_every_client() -> None:
    module = _module()
    args = ["--min-openssl", "1.1.1"]
    for client in module.SUPPORTED_CLIENTS:
        args += ["--require-client", client]
    result = _run(*args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "handshake: TLSv1.3" in result.stdout
    assert "untrusted certificate refused:" in result.stdout
    assert "tls 1.2 downgrade refused:" in result.stdout
    for name in ("urllib", *module.SUPPORTED_CLIENTS):
        assert f"https fetch ok: {name}" in result.stdout
    assert result.stdout.rstrip().endswith("TLS smoke passed")


def test_an_openssl_below_the_floor_fails() -> None:
    result = _run("--min-openssl", "99.0.0")
    assert result.returncode == 1
    assert "below the required 99.0.0" in result.stderr
    assert "TLS smoke passed" not in result.stdout


def test_the_floor_argument_is_required_and_validated() -> None:
    assert _run().returncode == 2
    result = _run("--min-openssl", "latest")
    assert result.returncode == 1
    assert "not an OpenSSL version" in result.stderr


def test_the_loaded_version_is_read_from_the_version_string() -> None:
    """``ssl.OPENSSL_VERSION_INFO[:3]`` reads (3, 6, 0) for OpenSSL 3.6.5."""
    module = _module()
    reported = tuple(int(p) for p in ssl.OPENSSL_VERSION.split()[1].split(".")[:3])
    assert module.openssl_version()[:3] == reported
    with pytest.raises(ValueError, match="not an OpenSSL version"):
        module._parse_version("3.x")


def test_every_tls_context_is_made_by_a_helper_that_requires_tls_1_3() -> None:
    """No context may allow TLS 1.0/1.1 (CodeQL py/insecure-protocol, PR #420).

    ``ssl.SSLContext`` and ``ssl.create_default_context`` leave the minimum
    protocol version to the build's defaults. Every context in the script comes
    from one of two helpers, and each helper sets TLS 1.3 before returning.
    """
    tree = ast.parse(_SCRIPT.read_text(encoding="utf-8"))
    makers: dict[str, list[str]] = {}
    for function in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for call in [n for n in ast.walk(function) if isinstance(n, ast.Call)]:
            name = ast.unparse(call.func)
            if name in {"ssl.SSLContext", "ssl.create_default_context"}:
                makers.setdefault(function.name, []).append(name)
    assert makers == {
        "_server_context": ["ssl.SSLContext"],
        "_client_context": ["ssl.create_default_context"],
    }, makers
    module = _module()
    assert module._client_context(None).minimum_version == ssl.TLSVersion.TLSv1_3
    for helper in ("_server_context", "_client_context"):
        source = ast.unparse(next(n for n in ast.walk(tree) if getattr(n, "name", "") == helper))
        assert "context.minimum_version = ssl.TLSVersion.TLSv1_3" in source, helper


def test_docker_build_runs_the_smoke_in_the_built_image_before_the_scan() -> None:
    names, step = _smoke_step()
    run = str(step["run"])
    assert step.get("env") == {"IMAGE": "mercury-agent:${{ github.sha }}"}
    assert 'docker run --rm -i --network none --entrypoint python "${IMAGE}" -' in run
    assert "< scripts/image_tls_smoke.py" in run
    assert "continue-on-error" not in step and "if" not in step, "the smoke must be blocking"
    order = [names.index(n) for n in ("Build Docker image", str(step["name"]))]
    order.append(names.index("Scan Docker image with Trivy"))
    assert order == sorted(order), "build, then prove TLS, then scan"


def test_the_floor_is_the_dockerfiles_fixed_openssl_version() -> None:
    _names, step = _smoke_step()
    run = str(step["run"])
    sed = re.search(r"sed -n 's/(.+?)/\\1/p' Dockerfile", run)
    assert sed is not None, "the floor must be read from the Dockerfile, not typed twice"
    assert sed.group(1) == r"^ARG OPENSSL_FIXED_VERSION=\([0-9.]*\)-.*$"
    assert '--min-openssl "${floor}"' in run and 'test -n "${floor}"' in run
    arg = re.search(
        r"^ARG OPENSSL_FIXED_VERSION=([0-9.]*)-.*$", _DOCKERFILE.read_text(), re.MULTILINE
    )
    assert arg is not None and re.fullmatch(r"\d+\.\d+\.\d+", arg.group(1)), arg


def test_every_required_client_is_supported_and_locked_for_the_image() -> None:
    module = _module()
    _names, step = _smoke_step()
    required = re.findall(r"--require-client (\S+)", str(step["run"]))
    assert sorted(required) == sorted(module.SUPPORTED_CLIENTS)
    lock = tomllib.loads((_REPO / "uv.lock").read_text(encoding="utf-8"))
    locked = {package["name"] for package in lock["package"]}
    assert set(required) <= locked, set(required) - locked


def test_the_image_build_proves_no_openssl_config_snippet_is_present() -> None:
    """OpenSSL 3.6 reads /etc/ssl/openssl.cnf.d; a snippet there changes the defaults."""
    dockerfile = _DOCKERFILE.read_text(encoding="utf-8")
    assert 'test -z "$(find /etc/ssl/openssl.cnf.d -mindepth 1 -print -quit)"' in dockerfile

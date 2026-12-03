#!/usr/bin/env python3
# Copyright (C) 2025 Steel Security Advisors LLC
# SPDX-License-Identifier: AGPL-3.0-or-later
r"""Prove that TLS works in the environment this is run from, end to end.

The deployment image replaces Debian trixie's OpenSSL with Debian's fixed
build (see the Dockerfile's FIXED IN PLACE notes). The image build proves the
package version and that CPython loads it; this script proves the swapped
library still does its job for everything the image uses it for. It is piped
into the built image by the Docker Build job, which was building and scanning
the image without ever running it:

* the loaded OpenSSL is at or above ``--min-openssl``;
* a TLS server and a verifying client complete a TLS 1.3 handshake and
  exchange data over HTTPS;
* a client that does not trust the server's certificate is refused;
* a client that offers at most TLS 1.2 is refused (every context here sets
  TLS 1.3 as its minimum, so no older protocol is ever allowed);
* each ``--require-client`` library fetches the same page over HTTPS with
  verification on, so the HTTP stacks the image ships are exercised too.

The certificate is made with the environment's own ``openssl`` program, which
exercises the swapped binary as well. Nothing leaves the loopback interface,
so the check runs with networking disabled.

Usage::

    python scripts/image_tls_smoke.py --min-openssl 3.6.5 \\
        --require-client requests --require-client httpx --require-client aiohttp
    docker run --rm -i --network none --entrypoint python IMAGE - \\
        --min-openssl 3.6.5 < scripts/image_tls_smoke.py
"""

from __future__ import annotations

import argparse
import asyncio
import http.server
import importlib
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

#: HTTP client libraries this script knows how to drive over TLS.
SUPPORTED_CLIENTS = ("requests", "httpx", "aiohttp")

_BODY = b"mercury-tls-smoke-ok"
_TIMEOUT_S = 20


def openssl_version() -> tuple[int, ...]:
    """Return the loaded OpenSSL's upstream version, e.g. ``(3, 6, 5)``.

    ``ssl.OPENSSL_VERSION_INFO`` is not used: for OpenSSL 3.x it reports the
    patch level in a different field, so ``[:3]`` reads ``(3, 6, 0)`` for 3.6.5.
    """
    return _parse_version(ssl.OPENSSL_VERSION.split()[1])


def _parse_version(text: str) -> tuple[int, ...]:
    parts = text.split(".")
    if not 2 <= len(parts) <= 4 or not all(part.isdigit() for part in parts):
        raise ValueError(f"not an OpenSSL version: {text!r}")
    return tuple(int(part) for part in parts)


def _make_certificate(directory: Path) -> tuple[Path, Path]:
    """Create a self-signed localhost certificate with the local ``openssl``."""
    openssl = shutil.which("openssl")
    if openssl is None:
        raise RuntimeError("the openssl program is not on PATH")
    cert, key = directory / "cert.pem", directory / "key.pem"
    subprocess.run(  # noqa: S603 - fixed argv, no shell, resolved binary
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=DNS:localhost",
        ],
        check=True,
        capture_output=True,
        timeout=_TIMEOUT_S,
    )
    return cert, key


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(_BODY)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(_BODY)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the smoke output to this script's own lines."""


class _QuietServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: object, client_address: object) -> None:
        """A refused handshake is an expected outcome here, not a server error."""


def _server_context(cert: Path, key: Path) -> ssl.SSLContext:
    """The only server context this script makes: TLS 1.3 and nothing older."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.load_cert_chain(str(cert), str(key))
    return context


def _client_context(cafile: Path | None) -> ssl.SSLContext:
    """The only verifying client context this script makes: TLS 1.3 and nothing older.

    Args:
        cafile: Certificate to trust, or ``None`` for the default trust store.
    """
    context = ssl.create_default_context(cafile=None if cafile is None else str(cafile))
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    return context


def _serve(cert: Path, key: Path) -> tuple[_QuietServer, int]:
    server = _QuietServer(("127.0.0.1", 0), _Handler)
    server.socket = _server_context(cert, key).wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def _check_handshake(port: int, cert: Path) -> str:
    """Complete a verifying handshake and return a description of it."""
    context = _client_context(cert)
    with (
        socket.create_connection(("127.0.0.1", port), timeout=_TIMEOUT_S) as raw,
        context.wrap_socket(raw, server_hostname="localhost") as tls,
    ):
        version, cipher = tls.version(), tls.cipher()
    if version != "TLSv1.3":
        raise RuntimeError(f"negotiated {version}, expected TLSv1.3")
    return f"{version} {cipher[0] if cipher else '?'}"


def _check_untrusted_is_refused(port: int) -> str:
    """A client with the default trust store must refuse the self-signed server."""
    context = _client_context(None)
    try:
        with (
            socket.create_connection(("127.0.0.1", port), timeout=_TIMEOUT_S) as raw,
            context.wrap_socket(raw, server_hostname="localhost"),
        ):
            pass
    except ssl.SSLCertVerificationError as exc:
        return exc.verify_message
    raise RuntimeError("an untrusted certificate was accepted")


def _check_downgrade_is_refused(port: int, cert: Path) -> str:
    """A client that offers at most TLS 1.2 must be refused by the server."""
    context = _client_context(cert)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.maximum_version = ssl.TLSVersion.TLSv1_2
    try:
        with (
            socket.create_connection(("127.0.0.1", port), timeout=_TIMEOUT_S) as raw,
            context.wrap_socket(raw, server_hostname="localhost"),
        ):
            pass
    except ssl.SSLError as exc:
        return str(exc.reason)
    raise RuntimeError("the server accepted a TLS 1.2 handshake")


def _fetch_stdlib(url: str, cert: Path) -> bytes:
    context = _client_context(cert)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context)
    )
    with opener.open(url, timeout=_TIMEOUT_S) as response:
        return bytes(response.read())


def _fetch_with(client: str, url: str, cert: Path) -> bytes:
    """Fetch ``url`` with one third-party client, verifying against ``cert``."""
    module = importlib.import_module(client)
    if client == "requests":
        session = module.Session()
        session.trust_env = False
        return bytes(session.get(url, verify=str(cert), timeout=_TIMEOUT_S).content)
    if client == "httpx":
        context = _client_context(cert)
        with module.Client(verify=context, trust_env=False, timeout=_TIMEOUT_S) as http:
            return bytes(http.get(url).content)
    if client == "aiohttp":
        context = _client_context(cert)

        async def fetch() -> bytes:
            timeout = module.ClientTimeout(total=_TIMEOUT_S)
            async with (
                module.ClientSession(timeout=timeout, trust_env=False) as session,
                session.get(url, ssl=context) as response,
            ):
                return bytes(await response.read())

        return asyncio.run(fetch())
    raise ValueError(f"unsupported client: {client}")


def run(min_openssl: tuple[int, ...], clients: list[str]) -> list[str]:
    """Run every check and return one human-readable line per check passed.

    Args:
        min_openssl: Lowest acceptable loaded OpenSSL version.
        clients: Third-party HTTP client libraries that must fetch over TLS.

    Returns:
        A line for each check that passed.

    Raises:
        RuntimeError: A check failed.
    """
    loaded = openssl_version()
    if loaded < min_openssl:
        raise RuntimeError(
            f"loaded {ssl.OPENSSL_VERSION!r} is below the required "
            f"{'.'.join(map(str, min_openssl))}"
        )
    lines = [f"openssl: {ssl.OPENSSL_VERSION}"]
    with tempfile.TemporaryDirectory() as tmp:
        cert, key = _make_certificate(Path(tmp))
        server, port = _serve(cert, key)
        try:
            url = f"https://localhost:{port}/"
            lines.append(f"handshake: {_check_handshake(port, cert)}")
            lines.append(f"untrusted certificate refused: {_check_untrusted_is_refused(port)}")
            lines.append(f"tls 1.2 downgrade refused: {_check_downgrade_is_refused(port, cert)}")
            for name, fetch in [("urllib", _fetch_stdlib)] + [
                (client, lambda u, c, client=client: _fetch_with(client, u, c))
                for client in clients
            ]:
                body = fetch(url, cert)
                if body != _BODY:
                    raise RuntimeError(f"{name} returned {body!r} over TLS")
                lines.append(f"https fetch ok: {name}")
        finally:
            server.shutdown()
            server.server_close()
    return lines


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--min-openssl",
        required=True,
        help="lowest acceptable loaded OpenSSL version, e.g. 3.6.5",
    )
    parser.add_argument(
        "--require-client",
        action="append",
        default=[],
        choices=SUPPORTED_CLIENTS,
        help="HTTP client library that must fetch over TLS (repeatable)",
    )
    args = parser.parse_args(argv)
    try:
        lines = run(_parse_version(args.min_openssl), list(args.require_client))
    except (RuntimeError, ValueError, OSError, ImportError, subprocess.SubprocessError) as exc:
        print(f"TLS smoke FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    print("TLS smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

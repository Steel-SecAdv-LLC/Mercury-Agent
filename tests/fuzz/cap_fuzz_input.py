# Copyright (C) 2025 Steel Security Advisors LLC
# SPDX-License-Identifier: AGPL-3.0-or-later
"""How the Atheris CAP harness turns fuzzer bytes into a parser document.

Kept free of Atheris (which installs only on Linux x86_64) so the tests can
feed every seed through exactly the path the fuzzer uses.
"""

from __future__ import annotations

#: Upper bound on one fuzz input, in bytes; it is also the libFuzzer
#: ``-max_len`` the workflow passes. Real CAP alerts run from a few kilobytes to
#: tens of kilobytes (the multilingual MeteoSwiss seed is 10.7 KB), and a bound
#: below a seed would cut its closing tags, so the parsers would see malformed
#: XML instead of the alert. 64 KiB keeps every real alert whole.
MAX_DOCUMENT_BYTES = 65536


def document_from_bytes(data: bytes) -> str:
    """Decode fuzzer bytes into the document handed to both parsers.

    The bytes are decoded as UTF-8 (invalid sequences replaced) rather than
    through ``FuzzedDataProvider``, so a seed file is the exact document the
    parsers see and mutations stay close to real alerts.

    Args:
        data: Fuzzer-generated input.

    Returns:
        The document text, at most ``MAX_DOCUMENT_BYTES`` bytes of input.
    """
    return data[:MAX_DOCUMENT_BYTES].decode("utf-8", errors="replace")

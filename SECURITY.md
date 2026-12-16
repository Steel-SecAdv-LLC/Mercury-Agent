# Security Policy

## Mercury Agent Security Framework

Mercury Agent is a security-focused AI framework developed by Steel Security Advisors LLC. We take security seriously and are committed to maintaining the integrity, confidentiality, and availability of our systems and user data.

## Supported Versions

Security updates are provided for the latest minor release line. Older
minor lines reach end-of-life when a new minor is published; users are
expected to upgrade promptly. Critical CVEs may be back-ported to the
immediately previous line at the maintainers' discretion.

| Version | Status               | Security updates |
| ------- | -------------------- | ---------------- |
| 3.1.x   | **Current**          | :white_check_mark: |
| 3.0.x   | Previous (EOL on next minor) | Critical CVEs only |
| < 3.0   | End-of-life          | :x:              |

## Reporting a Vulnerability

We appreciate the security community's efforts in helping keep Mercury Agent secure. If you discover a security vulnerability, please follow our responsible disclosure process.

### How to Report

1. **Email**: Send a detailed report to steel.sa.llc@mercuryagent.global
2. **Subject Line**: Use the format `[SECURITY] Mercury Agent: Brief Description`
3. **PGP Encryption**: For sensitive reports, request our PGP public key

### What to Include

Please provide as much information as possible:

- **Description**: Clear explanation of the vulnerability
- **Impact**: Potential security impact and severity assessment
- **Steps to Reproduce**: Detailed reproduction steps
- **Affected Components**: Specific modules, files, or functions involved
- **Suggested Fix**: If you have recommendations for remediation
- **Environment**: Python version, OS, and relevant dependencies

### Response Timeline

- **Initial Response**: Within 48 hours
- **Assessment**: Within 7 days
- **Resolution Target**: Within 30 days for critical issues, 90 days for lower severity

### What to Expect

1. **Acknowledgment**: We will confirm receipt of your report
2. **Investigation**: Our security team will analyze the vulnerability
3. **Updates**: We will keep you informed of our progress
4. **Credit**: With your permission, we will credit you in our security advisories

## Security Features

### Code Security

Mercury Agent implements multiple layers of security:

- **Static Analysis**: Bandit security scanning in CI/CD pipeline
- **Dependency Scanning**: Regular audits with Safety and pip-audit
- **Type Safety**: Strict MyPy type checking enabled
- **Code Review**: Human-authored changes go through pull-request review; Dependabot patch/minor dependency updates auto-merge once every CI gate passes (`.github/workflows/dependabot-auto-merge.yml`), and major updates are held for human review

### Cryptographic Security

- **Post-Quantum Cryptography**: PQC backends for future-proof encryption
- **Secure Hash Functions**: SHA3-256 for integrity verification
- **Key Management**: Secure key generation and storage patterns
- **Operational primitives on AMA**: HKDF-SHA-256, HMAC-SHA-256, HMAC-SHA3-256, SHA3-256, PBKDF2-HMAC-SHA-256 and constant-time comparison in operational paths run on AMA Cryptography's native primitives, fail-closed, byte-identical to the standard-library calls they replaced (pinned on fixed vectors and RFC 5869 A.1). Three uses stay on the Python standard library: scrypt password hashing, TOTP's HMAC-SHA-1, and streamed SHA3-256 over whole audit files.
- **Secrets at rest**: TOTP secrets and the language-model provider keys an administrator stores from the console are sealed with AES-256-GCM (`api/secret_sealer.py`, AMA backend), each bound to its owner as associated data (the account id; `provider:<name>`), under `MERCURY_DATA_ENC_KEY` or a key derived from `AMA_MASTER_SEED`. Without a stable key the provider store refuses to keep a key rather than write it unsealed. `scripts/reseal_totp_secrets.py` rotates the key for both stores in one run and never overwrites a value it cannot open (see `docs/PLATFORM_HARDENING.md`).

### Post-Quantum Cryptography (PQC) Backend Audit Status

Mercury Agent uses NIST-approved post-quantum cryptographic algorithms
sourced from AMA Cryptography v5.0.0 (pinned in
`pyproject.toml [project.optional-dependencies].pqc` and via the
`ama-ref: v5.0.0` input that `.github/workflows/ci.yml` /
`.github/workflows/pqc-production-check.yml` pass to the
`build-ama-cryptography` composite action, which exports it internally
as `AMA_REF`):

| Algorithm | Parameter set | FIPS standard | Mercury type |
|-----------|---------------|---------------|--------------|
| ML-KEM (Kyber) | ML-KEM-1024 (NIST L5) | FIPS 203 | `KyberKeyPair`, `KyberEncapsulation` |
| ML-DSA (Dilithium) | ML-DSA-65 (NIST L3, ctx-aware §5.2) | FIPS 204 | `DilithiumKeyPair` |
| SLH-DSA (SPHINCS+) | SLH-DSA-SHAKE-128s (NIST L1) | FIPS 205 | `SlhDsaKeyPair(param_set="SHAKE-128s")` |
| SLH-DSA (SPHINCS+) | SLH-DSA-SHA2-256f (NIST L5) | FIPS 205 | `SlhDsaKeyPair(param_set="SHA2-256f")` |
| Legacy SPHINCS+ | SPHINCS+-SHA2-256f-simple | (pre-FIPS-205 NIST round-3 name) | `SphincsKeyPair` |

> **What the AMA dependency is, and is not.** AMA Cryptography is Mercury's
> **trust substrate** — the thing Mercury's own guarantees rest on — not a
> mission or a marketing claim. Stated exactly:
>
> * It **implements** NIST FIPS 203 (ML-KEM), FIPS 204 (ML-DSA) and FIPS 205
>   (SLH-DSA), and **passes the ACVP-Server known-answer-test vectors
>   bit-for-bit in CI** (`tests/security/test_nist_fips_kat.py`).
> * It has been **internally reviewed (AI-assisted)**. It is **not** CAVP- or
>   CMVP-validated, and it has **not** been independently audited.
> * Constant-time behaviour is **asserted** by the implementation; it has
>   **not** been independently verified.
>
> Passing the published test vectors is evidence the algorithms are implemented
> correctly. It is not certification, and the two are not interchangeable:
> "FIPS-certified" and "NIST-validated" are claims about a formal validation programme Mercury has not entered, and neither phrase may appear anywhere else in this repository (`scripts/doc_lint.py` fails CI on them). <!-- doc-lint: allow -->

The legacy `SphincsKeyPair` surface (Mercury's pre-v1.6.x SPHINCS+ entry
point) and the FIPS 205 `SlhDsaKeyPair` surface coexist: callers can
continue using the legacy `sphincs_sign`/`sphincs_verify` functions, or
upgrade to `slhdsa_sign`/`slhdsa_verify` for the parameter-driven FIPS
205 contract (with FIPS 205 §10.2 binding-context support). The
authoritative source-of-truth for the algorithm names exposed to
callers is `src/omni_mercury_engine/security/pqc_backends.py` (see the
`@dataclass DilithiumKeyPair / KyberKeyPair / SphincsKeyPair /
SlhDsaKeyPair` declarations).

| Backend | Status | Recommendation |
|---------|--------|----------------|
| AMA Cryptography (Native C, v5.0.0) | Community-tested, NOT externally audited | Production (sole backend — hard-required) |

**Important Security Considerations:**

1. **Algorithm vs Implementation**: The algorithms (ML-DSA-65, ML-KEM-1024, SLH-DSA) are NIST-approved (FIPS 203 / FIPS 204 / FIPS 205) and standardized. However, implementation correctness is NOT externally verified for the AMA Cryptography backend.

2. **Production Deployments**: For production deployments requiring compliance:
   - Obtain an independent security audit of the AMA Cryptography native C library
   - Consider FIPS 140-2 Level 3+ HSM for master secrets
   - Document risk acceptance for unaudited cryptographic code

3. **Sole Backend**: Mercury Agent **hard-requires** AMA Cryptography. There is no fallback chain — if AMA Cryptography is not installed, Mercury refuses to start. The native C library must be built for PQC algorithms:
   ```bash
   pip install "ama-cryptography @ git+https://github.com/Steel-SecAdv-LLC/AMA-Cryptography.git@v5.0.0"
   cmake -B build -DAMA_USE_NATIVE_PQC=ON && cmake --build build
   ```

4. **Universal Enforcement**: Mercury Agent refuses to run without real PQC cryptography at package import. `AMA_REQUIRE_REAL_PQC=true` is retained for legacy workflow readability, but the gate is no longer optional.

5. **Constant-Time Operation**: AMA Cryptography v5.0.0 enforces native-only operation unconditionally (INVARIANT-7 revised), so its constant-time C primitives are always in use — no configuration is needed or possible. `AMA_REQUIRE_CONSTANT_TIME` is a superseded compatibility flag: setting it changes no cryptographic behavior on a healthy install (AMA logs a deprecation warning), it redundantly fails closed on an install without the native backend (which Mercury's import-time PQC gate already refuses), and Mercury reads it only for diagnostics (`security.pqc_backends.require_constant_time()`, surfaced by `get_pqc_capabilities()` / `validate_pqc_environment()`). Leave it unset.

6. **HMAC routing (v1.7.x)**: AMA Cryptography v5.0.0 also surfaces
   HMAC-SHA-256 / HMAC-SHA-384 / HMAC-SHA-512 bindings
   (`native_hmac_sha256`, `native_hmac_sha256_2`, `native_hmac_sha384`,
   `native_hmac_sha512`), checked here against the RFC 4231 known answers;
   no CAVP/ACVP validation is claimed (`CAPABILITY_MATRIX.md` §3). Mercury's `native_jwt` module routes HS256,
   HS384, and HS512 through these bindings with no stdlib fallback
   (fail-closed). See
   `tests/security/test_native_jwt_ama_routing.py` for the RFC 4231 KAT
   and fail-closed route locks.

**KAT and ACVP evidence:**

- `tests/security/test_ama_kat.py` pins Ed25519 RFC 8032 §7.1 vectors,
  ML-DSA-65 round-trip, ML-KEM-1024 encaps/decaps round-trip,
  SPHINCS+ round-trip, and ML-DSA deterministic-signing reproducibility.
- `tests/security/test_nist_fips_kat.py` verifies bit-for-bit
  reproducibility against curated NIST ACVP-Server test vectors
  (FIPS 203, 204, 205): key generation for ML-DSA-65, ML-KEM-1024 and
  SLH-DSA-SHAKE-128s, ML-DSA-65 deterministic sigGen, ML-KEM-1024
  decapsulation and SLH-DSA-SHAKE-128s sigGen: eighteen vectors. It does not
  reproduce the curated ML-KEM encapsulation vectors (AMA exposes no
  derandomised encapsulation) and has none for SLH-DSA-SHA2-256f. Source:
  [usnistgov/ACVP-Server](https://github.com/usnistgov/ACVP-Server).

**References:**
- [NIST PQC Standardization](https://csrc.nist.gov/projects/post-quantum-cryptography)
- [FIPS 203 — ML-KEM](https://csrc.nist.gov/pubs/fips/203/final)
- [FIPS 204 — ML-DSA](https://csrc.nist.gov/pubs/fips/204/final)
- [FIPS 205 — SLH-DSA](https://csrc.nist.gov/pubs/fips/205/final)
- [AMA Cryptography](https://github.com/Steel-SecAdv-LLC/AMA-Cryptography)
- [CRYSTALS-Dilithium (pre-FIPS reference)](https://pq-crystals.org/dilithium/)
- [CRYSTALS-Kyber (pre-FIPS reference)](https://pq-crystals.org/kyber/)
- [SPHINCS+ (pre-FIPS reference)](https://sphincs.org/)

### Quantum-Risk Assessment (`security/quantum_risk_cyber.py`)

The module assesses any cryptographic inventory, and Mercury's own, against
published standards and caller-stated assumptions. It never uses invented
probabilities.

- **Classification.** Algorithm names, OIDs and CycloneDX CBOM entries are
  matched by exact token only:
  - FIPS 203/204/205, draft FIPS 206 and SP 800-208;
  - SP 800-57 strength bands;
  - pre-standard Kyber, Dilithium and SPHINCS+ names, which are flagged;
  - broken algorithms (SIKE, Rainbow, SHA-1, 3DES, RC4).

  Unrecognised names are reported as `unknown`, never guessed.
- **Deadlines.**
  - NIST IR 8547 (initial public draft): Shor-vulnerable algorithms at the
    112-bit level are deprecated after 2030, and all strengths are disallowed
    after 2035.
  - CNSA 2.0 "exclusively use by" dates are applied per category.
- **Exposure.** Mosca's inequality `x + y > z`:
  - `z` (years until a cryptographically relevant quantum computer) is the
    caller's assumption, given as a value or a probability curve. Without
    one, the report states the arrival time below which the asset is exposed.
  - Harvest-now-decrypt-later applies to confidentiality.
  - Signatures are at risk only while they must stay trusted.
- **Self-audit** (`python -m omni_mercury_engine.security.quantum_risk_cyber`)
  covers Mercury's own uses, each pinned by a test to its source file. Current
  findings:
  - The sovereign emergency tier verifies **Ed25519**, which is
    Shor-vulnerable (NIST disallowance 2035).
  - Under CNSA 2.0, these would change:
    - ML-DSA-65 → ML-DSA-87;
    - HMAC-SHA-256 → HMAC-SHA-384;
    - ChaCha20-Poly1305 and SHA3-256 are not in the suite.
  - Hybrid encryption (ML-KEM-1024 + AES-256-GCM) and sealed secrets
    (AES-256-GCM) already comply.

### API Security

- **Authentication**: JWT-based authentication with secure token handling
- **Rate Limiting**: Built-in rate limiting to prevent abuse (defaults: 100 req/min, burst of 20; `OMNI_RATE_LIMIT_REQUESTS_PER_MINUTE` / `OMNI_RATE_LIMIT_BURST`). A 429 carries the bucket's real refill time in `Retry-After`. Static assets under `/static` are exempt, so one console load does not spend the burst. IPv6 clients sharing a /64 share one rate-limit identity (`MERCURY_IPV6_RATE_LIMIT_PREFIX`), so a single allocation cannot mint fresh identities per address.
- **Serving bounds, single-sourced** (`omni_mercury_engine.serving_limits`; every value validated at startup, served to operators at `GET /api/v1/detect/flagship/limits` and in OpenAPI `info.x-serving-limits`): a 10 MiB request-body cap on every route enforced before parsing (declared length refused up front, chunked bodies counted as they stream; 600 MiB on the authenticated `/api/v1/models` upload surface, 64 MiB on `/api/v1/assessment`, 32 MiB on `/api/v1/review`), the flagship admission bound (default 8 concurrent calls — replays that recompute from supplied data and artifact reviews included — then 429 with `Retry-After`), per-request flagship caps (65,536 rows; 128-char `domain`; 256-char `subject_id`), bounded served replay (a causal finding is recomputed only up to the shipped instrument's own size: 5 columns, lags to 5), and the SSE alert-stream subscriber cap (64, then 503). Anonymous flagship callers share one novelty reference and it is never disclosed to them; per-caller references are keyed by account.
- **Artifact review uploads** (`POST /api/v1/review/upload`, `POST /api/v1/review/inline`; anonymous like the detection routes, metered by the same rate limiter). An upload is whatever a caller sends, so the path is built as a parser attack surface:
  - *Bounded before it expands.* The 32 MiB body cap (`MERCURY_REVIEW_MAX_BODY_BYTES`) applies before parsing; what the file decodes to is bounded again (`MERCURY_REVIEW_MAX_TEXT_CHARS` 1,000,000, `MERCURY_REVIEW_MAX_PIXELS` 25,000,000, `MERCURY_REVIEW_MAX_AUDIO_SECONDS` 600), each checked on a header or through a read limit before anything is inflated: a DOCX member is read through a byte limit whatever size the archive declares, a PDF stream is inflated within a budget, an image's pixel count is read from its header before a pixel is decoded, a recording's duration is computed from its header before a sample is converted. Past a bound the upload is refused with 413; it is never reviewed in part.
  - *Small original readers, one linear pass each.* DOCX is read without an XML parser (no entity expansion, no external references), PDF text by its text operators only (no interpreter, no fonts, no JavaScript, no embedded files), HTML by the standard library's tokenizer (scripts and styles dropped, nothing fetched), WAV by a RIFF reader written here. Images are decoded by Pillow. No reader uses a pattern that an input can make rescan itself (`tests/review/test_decode.py` holds the inputs that did, on the first draft). Compressed audio, encrypted archives and scanned PDFs are refused (415 / 422) with the reason, not approximated.
  - *The harm-uplift gate reads the upload first.* The step that measures a decoded upload carries the `GATED_BOUNDARY` capability contract: the gate reads a document's whole text and every upload's name before a feature is computed, a refusal is a 403 with a blocked `DecisionRecord`, and the engine's own two gates then run as on every detection. **What the gate cannot read:** words inside an image and speech in a recording are pixels and samples, not text; there is no OCR or speech recognition here, and each result says what was read (`review.harm_gate.read`) and what was not (`review.harm_gate.not_inspected`, `content_inspected`). The DecisionRecord itself repeats it: every review's record carries a `harm gate scope:` caveat stating in one sentence what the gate read and what it did not inspect, so a record read in isolation cannot suggest the content of an image or a recording was screened.
  - *Heavy work is bounded, on its own and with everything else.* At most `MERCURY_REVIEW_MAX_CONCURRENT` (default 2) reviews are decoded and measured at once, and each also holds a slot of the flagship admission bound from decode to decision (429 when either is full); scoring runs under the flagship engine lock. Measured worst cases for one upload at the default bounds: a 25-megapixel image about 2 s and 0.5 GB (it is reduced to 720 pixels on its longer side as it is decoded), a 600-second recording about 2.5 s and 0.6 GB, a 1,000,000-character document about 2.6 s including the harm gate's reading of all of it.
  - *Nothing uploaded is kept.* The file is held in memory for the request. The result and the detection history carry its SHA-256, size and name (reduced to a base name, 255 characters); a document's flagged segments are quoted in the response to the caller (120 characters each) and are not stored.
- **Provider administration** (`PUT`/`DELETE /api/v1/voice/backends/{provider}`, `POST /api/v1/voice/backends/{provider}/test`, `POST`/`DELETE /api/v1/voice/backends/select`): administrator only (401 without credentials, 403 without the `admin` permission). A stored key is never returned by any route. A stored or tested endpoint passes the same egress gate the adapters use, so a private address or plain-http cloud endpoint is a 422. A key given to the connection test is used for that call and not stored. Every change is logged under the administrator's id, with the verdict and HTTP status only, never text derived from a request that carried the key.
- **Read-only discovery routes**: `GET /api/v1/voice/backends` (anonymous) reports whether each provider's key is set, never its value; the catalog routes (`/api/v1/catalog/...`) publish declarations the package already ships in source and change no state.
- **Voice routes are scoped to the caller**: conversation history, follow-up context, agent memory and the proactive alert stream (`GET /api/v1/voice/alerts`) are bounded to the authenticated principal (and session where it matters); the stream authenticates from the same headers as every other voice route and carries nothing for other accounts.
- **Input Validation**: Comprehensive input sanitization and validation
- **`/health`**: unauthenticated and exempt from rate limiting, so load balancers and container health checks can poll it. It returns only `status` and `version`; process uptime would reveal when the service last restarted, so it is exported as `omni_mercury_uptime_seconds` on `/metrics` instead.
- **`/metrics`**: unauthenticated Prometheus exposition. Prometheus' security model says instrumented `/metrics` endpoints must not be exposed to the internet, so the platform's Caddy edge answers 404 for it and Prometheus scrapes the API over the internal network. Restrict it the same way if you expose the API directly.
- **CORS Configuration**: Environment-aware cross-origin resource sharing
  - Production: cross-origin access requires explicit `MERCURY_CORS_ORIGINS` configuration; unset means same-origin only (fail-closed)
  - Development: Allows localhost origins by default
- **PII Masking**: Automatic redaction of sensitive data in logs
  - Email addresses, phone numbers, SSNs, credit cards
  - API keys, bearer tokens, IP addresses

### Data Protection

- **Encryption at Rest**: AES-256 encryption for sensitive data
- **Encryption in Transit**: TLS 1.3 for all network communications
- **Data Minimization**: Collection limited to necessary data only
- **Language-model egress**: nothing is sent to a language-model provider unless an administrator selects one for the voice. Once selected, a free-text question that falls to the search sends the question and at most 8 of the records the retriever found for that caller (each clipped to 400 characters) to the provider, and the reply is clipped to 1,600 characters. Grounded answers (the detection record, the code, the narrative engine) never go to a model. Local servers (Ollama, LM Studio, vLLM, llama.cpp) are reached on a loopback host only, private addresses only under the offline opt-in; under `MERCURY_OFFLINE` every cloud provider is refused at the egress gate.
- **Audit Logging**: Comprehensive logging for security events
- **Cryptographic Audit Trail**: Tamper-evident logging of all PQC operations
  - `CryptoAuditTrail` class for operation tracking
  - Thread-safe with configurable max entries (10,000 default)
  - Failure summary reporting for security analysis
  - `validate_pqc_environment()` for production readiness checks

## Security Best Practices for Users

### Deployment

1. **Environment Variables**: Store secrets in environment variables, never in code
2. **Network Security**: Deploy behind a firewall with proper network segmentation
3. **Container Security**: Use minimal base images and scan for vulnerabilities
4. **Access Control**: Implement principle of least privilege

### Configuration

```yaml
# Example secure configuration
security:
  encryption:
    enabled: true
    algorithm: AES-256-GCM
  authentication:
    require_auth: true
    token_expiry: 3600
  rate_limiting:
    enabled: true
    requests_per_minute: 100
  logging:
    security_events: true
    pii_masking: true
```

### Updates

- **Regular Updates**: Keep Mercury Agent and dependencies updated
- **Security Advisories**: Watch the GitHub repository and its Security Advisories page
- **Vulnerability Monitoring**: Use tools like Dependabot or Snyk

### Verifying a Release

A release's provenance and SBOMs can be checked locally, by anyone, without
trusting the release workflow:

```bash
python scripts/verify_release.py v3.2.0 --download --image ghcr.io/steel-secadv-llc/mercury-agent
```

It checks that the wheel and sdist name the tag's version; that
`provenance.json` and `SBOM.spdx.json` list exactly those files with their
on-disk sha256; that the CycloneDX dependency SBOM's root component is
`mercury-agent-global` at that version; that `gh attestation verify` accepts
every artifact against this repository, the tag's ref and `release.yml` as the
signing workflow; and (with `--image`) that the tagged image resolves to a
digest carrying a provenance attestation. Each check reports PASS, FAIL or
UNVERIFIED (a missing `gh`/`docker` is never reported as a pass); exit 0 means
everything requested verified.

**Releases that can pass:** only those built after the Sigstore attestation
and dependency-SBOM steps were added to `release.yml`. v3.0.0 and earlier
were never signed and carry no CycloneDX SBOM, so the tool reports them as
FAIL on those checks — that is the accurate answer, not a tool defect.

## Ethical Security Considerations

Mercury Agent includes security intelligence capabilities. Users must:

1. **Legal Compliance**: Ensure all usage complies with applicable laws
2. **Authorization**: Obtain proper authorization before security testing
3. **Data Privacy**: Handle any personal data in accordance with privacy regulations
4. **Responsible Use**: Use security features only for legitimate purposes

## Known Security Considerations

### Third-Party Dependencies

- **PyTorch**: GPU acceleration library with its own security considerations
- **NumPy/SciPy**: Numerical libraries - keep updated for security patches
- **FastAPI**: Web framework - follow OWASP guidelines for API security
- **Language-model providers**: a selected cloud provider (OpenAI, Anthropic, xAI, Google, Cohere, DeepSeek, Mistral, Groq, Together, Fireworks, OpenRouter, Perplexity, Hugging Face, Cursor, Azure OpenAI, or an operator-named OpenAI-compatible endpoint) is a third party that receives the data described under Language-model egress; its own retention and training terms apply. Select a local server, or none, where that data must not leave the host.
- **Optional libraries are imported on first use**: PyTorch Lightning, torchmetrics, matplotlib, SymPy, SHAP, LIME and DeepFace/TensorFlow load when the code that needs them first runs, not when `omni_mercury_engine` is imported. Pin and scan them like any other dependency (see Two-Tier Dependency-CVE Coverage below); a vulnerable copy that is installed but never used is no longer imported at start-up, and one that is used is imported at that point.

### Machine Learning Security

- **Model Integrity**: Verify model checksums before loading
- **Adversarial Inputs**: Be aware of potential adversarial attacks on ML models
- **Distribution drift**: the drift ensemble (per-feature KS and PSI, covariance, and a principal-axis KS test) flags a batch that differs from the reference, and the decision layer defers at MEDIUM severity or above. It is a statistical test, not an adversarial-robustness guarantee: a crafted input drawn from the reference distribution is not drift, and a batch whose width differs from the reference is reported `incomparable` and not deferred. See [`CAPABILITY_MATRIX.md`](CAPABILITY_MATRIX.md) and [`docs/runbooks/data-drift.md`](docs/runbooks/data-drift.md).
- **Artifact review is a consistency check, not forensics**: it flags a part of an upload that is unlike the rest of the same upload. Its three checkpoints were fitted and calibrated on procedural reference artifacts (repository prose, generated textures, generated voiced signals) with procedurally inserted material; `artifacts/artifact_review.json` records what that measures, and each checkpoint states its certificate's scope in every record. An upload unlike that family is tested for and deferred where the test sees it, and the test does not see everything (measured: most Python source files uploaded as documents are judged, not deferred). A clear result is not evidence that a file is authentic, and an artifact altered throughout has no unaltered bulk to be measured against.
- **Training Data**: Ensure training data is from trusted sources

### Autonomous Self-Modification (Governed, Fail-Closed)

**Threat.** A recursively self-improving agent that can change its own live
decision boundary without evidence or review is a security risk in its own
right: a poisoned feedback stream could drive the reflexion critic to move the
operating threshold into a blind spot, or drive the online-learning pipeline to
retrain on adversarial drift. Mercury contains both arrows — reflexion threshold
adaptation (`agentic/orchestration.py`) and drift-/performance-triggered
recalibration (`ml/online_learning.py`).

**Control (Phase 3 governed self-improvement).** Neither arrow may mutate live
behaviour autonomously. Each proposed change is routed through an engine-owned,
fail-closed governance seam (`omni_mercury_engine.governance.self_improvement`)
before it can take effect:

- The **default policy withholds every autonomous change.** The live operating
  point or model only changes through an evidence-backed, human-approved
  promotion executed out of band.
- The **gate-backed policy** routes a proposal through the Phase 2 promotion gate
  (`research/governed_fusion/promotion_gate.py`), which re-checks the σ_Immutable,
  benevolence, conformal-coverage, and Lyapunov floors and the external-label
  fitness bucket. A gate `promote` is **queued for human approval**, never
  auto-applied.
- An adversarial or malformed proposal therefore fails closed: with no held-out
  promotion evidence it is rejected; with a regressed metric it is rejected; with
  a tripped safety floor it is rejected.
- The only path that applies an autonomous change is an **explicit, named**
  `MeasurementGovernance` used solely by offline held-out measurement harnesses —
  it is never the production default, so any adapting context is auditable as a
  measurement.

Every disposition is recorded to an append-only audit trail. See
[ARCHITECTURE.md](ARCHITECTURE.md) ("Governed Self-Improvement Seam") and
[docs/PHASE3_GOVERNANCE.md](docs/PHASE3_GOVERNANCE.md) for the full contract.

## Current Vulnerability Status

*Last Review: 2026-11-06*

### Fixed in Place (not accepted)

Where Debian trixie has no fix but Debian unstable does, and the fixed build depends only on libraries trixie already satisfies (`libc6` up to 2.41), the Dockerfile's runtime stage installs Debian's fixed build instead of accepting the CVE. The source is `snapshot.debian.org` at a pinned timestamp per fix (`DEBIAN_FIX_SNAPSHOT`, `DEBIAN_OPENSSL_FIX_SNAPSHOT`), signature-verified against `debian-archive-keyring`, at APT priority 1 (nothing is taken from it implicitly), and deleted in the same layer; the build then proves each installed version with `dpkg-query` and the loaded `sqlite3`/`zlib`/OpenSSL runtime versions.

| Package | Fixed build installed | CVEs remediated |
|---------|-----------------------|-----------------|
| `zlib1g` | `1:1.3.dfsg+really1.3.2-4` | CVE-2026-76844 (`gz_write()` overflow), CVE-2026-85091 (`gz_vacate()` overflow) |
| `libsqlite3-0` | `3.54.1-2` | CVE-2026-119373 (FTS5 `fts5MergeRowidLists()`), CVE-2026-119374 (corrupted FTS5 index), CVE-2026-119379 (session changesets) |
| `libacl1` | `2.4.0-1` | CVE-2026-54369 (`acl_*_file()` symlink traversal) |
| `libsystemd0`, `libudev1` | `262.2-1` | CVE-2026-16742 (`systemd-homed` signature verification) |
| `libssl3t64`, `openssl`, `openssl-provider-legacy` | `3.6.5-2` | CVE-2026-124709 (QUIC server reset-stream state), CVE-2026-107494 (QUIC `RETIRE_CONNECTION_ID` queueing, OOM) |

Trivy keys Debian findings on the image's release (13) and trixie's advisory has no fixed version, so it still reports these CVEs against the fixed builds. [`trivy-fixed-in-place.rego`](trivy-fixed-in-place.rego), passed to both blocking gates as `ignore-policy`, ignores each CVE **only at the exact fixed version** above. Measured with the CI-pinned trivy 0.70.0 (2026-11-06): the fixed runtime layer scans to 0 CRITICAL/HIGH findings; the unmodified trixie layer, scanned with the same ledger and policy, still fails with all eight package findings — so a reverted or downgraded package reopens the gate rather than hiding. For OpenSSL the Docker Build job additionally runs `scripts/image_tls_smoke.py` inside the built image: the loaded library must be at or above the fixed version, complete a verified TLS 1.3 handshake, refuse an untrusted certificate and serve each HTTP client the image ships; and the image build proves `/etc/ssl/openssl.cnf.d` is empty. `tests/security/test_fixed_in_place_os_packages.py` holds the Dockerfile versions and the policy identical and keeps the policy CVEs out of the acceptance ledger. The `sqlite3` shell, whose `.recover` command injection (CVE-2026-119586) is unfixed through 3.54.1, stays uninstalled; that test pins it.

`ncurses` and `util-linux` are fixed in unstable too, but their fixed builds require `libc6 >= 2.42` (trixie ships 2.41); curing them in place would mean replacing the C library, so they remain accepted below.

### Accepted Vulnerabilities (with Mitigations)

The machine-enforced accepted-risk ledger is [`.trivyignore`](.trivyignore). The blocking deployment-image Trivy gates (`.github/workflows/ci.yml` Docker job and `.github/workflows/security.yml`, both `severity: CRITICAL,HIGH` / `exit-code: 1`) run with `ignore-unfixed: false` plus that file, so:

- every acceptance is **enumerated** (one CVE per line), **expiring** (`exp:` dates at the 90-day review cadence — an expired entry fails the gate until re-reviewed), and reviewable in one place;
- a **new** unfixed CRITICAL/HIGH finding not in the ledger **blocks the merge** — the previous blanket `ignore-unfixed: true` posture, which waived the entire unfixed-OS-CVE class invisibly, is retired;
- fixable CVEs never enter the ledger: the Dockerfile's runtime-stage `apt-get upgrade -y` and the repo-wide `pip >= 26.1` floor are the fix path, and a fixable CRITICAL/HIGH finding fails the gate.

The only path-level skips are the eight `skip-files` entries in those workflows — vendored torch/tensorflow headers and the scipy/skimage dataset-registry files that Trivy's secret scanner misclassifies — documented in the CHANGELOG security entries.

Current accepted-risk posture (as measured by the blocking gates' own
built-image scan — trivy 0.70.0 via `aquasecurity/trivy-action@v0.36.0`,
the version the enforcing workflows run), **re-enumerated 2026-06-30
against the shipped Debian trixie base** (`python:3.14-slim-trixie`,
Debian 13.5) after the Python 3.13 → 3.14 base-image bump, and
**re-checked 2026-07-02** after the vulnerability DB published four new
unfixed CRITICAL/HIGH findings (gzip, glib — both eliminated from the
image, not accepted; see below), and **re-reviewed 2026-07-09** after
the vulnerability DB published CVE-2026-53615 against `util-linux`
(added to the ledger, not eliminated — see below), and **re-reviewed
2026-09-27** (Debian 13.7) after the scheduled Security run went red on
the expired ncurses entry plus five new unfixed HIGH findings, and
**re-reviewed 2026-11-01** (two new `libsqlite3-0` findings) and
**re-reviewed 2026-11-05** (one new `zlib1g` finding) after the
vulnerability DB published them against an unchanged image (see
below), and **re-reviewed 2026-11-21** (one new `openssl` finding, see
below), and **re-reviewed 2026-12-16** (two new findings: `dpkg` and the
`sqlite3` shell, see below); every retained entry cross-checked against
the Debian Security Tracker (trixie `<no-dsa>`, open or
vulnerable-everywhere, no fixed version):

- **Total accepted:** 7 CVEs — **Critical:** 0, **High:** 7 (as of 2026-12-16)
- All are Debian-**trixie** OS packages with **no upstream fix available**; none sits on an untrusted-input path in the shipped API; the container runs as non-root UID 1000 with SUID/SGID bits stripped
- All are genuinely irreducible: `ncurses` (`libtinfo6`/`libncursesw6`/`ncurses-base`/`ncurses-bin`) is linked by bash and CPython itself (the `readline`/`curses` stdlib modules), and the `util-linux` family (`util-linux`/`bsdutils` are Debian-essential; `libuuid1`/`libblkid1` back CPython and `coreutils`) cannot be removed without breaking the interpreter or the image's update path. Its one removable member, `mount` (the SUID `mount(8)` entry point of three of the four 2026-09-27 util-linux CVEs), is purged. The genuinely removable packages were **eliminated outright** rather than accepted: `perl-base` — which carried both former CRITICALs — is purged in the Dockerfile (together with its `adduser` consumer), `gzip` and `libglib2.0-0` followed on 2026-07-02, as did the Mesa GL stack before them (see below)

| CVE | Severity | Component (trixie version) | Status | Mitigation |
|-----|----------|-----------|--------|------------|
| CVE-2025-69720 | High | ncurses (libncursesw6 et al. 6.5+20250216-2) | trixie `<no-dsa>`, no fix | The overflow is in the `infocmp(1)` CLI (`progs/infocmp.c`), not the shared libraries; Mercury never runs `infocmp`. Libraries linked by bash and CPython's `readline`/`_curses`. Re-reviewed 2026-09-27; expires 2026-12-26 |
| CVE-2026-76642, CVE-2026-78409, CVE-2026-78410 | High | util-linux (2.41.5-0+deb13u1) | trixie `<no-dsa>`, no fix | SUID `mount(8)` X-mount.* hook / X-mount.subdir / restricted-bind-mount flaws. The `mount` package (`mount`/`umount`/`losetup`/`swapon`) is **purged** from the image, removing the vulnerable entry point; `libmount1` remains only for util-linux's own tools. Added 2026-09-27; expire 2026-12-26 |
| CVE-2026-78408 | High | util-linux (2.41.5-0+deb13u1) | trixie `<no-dsa>`, no fix | `nsenter --join-cgroup` fd leak; requires a *privileged operator* running `nsenter` against an attacker-controlled target. The container runs no `nsenter` and has no root operator. Added 2026-09-27; expires 2026-12-26 |
| CVE-2026-91094 | High | dpkg (1.22.22) | trixie vulnerable, fixed only in forky/sid (1.23.12) | Symlink traversal when unpacking "3.0 (quilt)" *source* packages. The vulnerable code is `dpkg-source(1)`/`Dpkg::Source`, shipped in `dpkg-dev`/`libdpkg-perl` — neither installed, and the runtime never unpacks source packages (machine-checked: `test_dockerfile_installs_no_dpkg_source_tooling`). The flagged `dpkg` binary package is Debian Essential. Added 2026-12-16; expires 2027-03-16 |
| CVE-2026-119586 | High | sqlite3 (libsqlite3-0 3.54.1-2, fixed in place) | trixie vulnerable, fixed only in sid (3.55.0-1) | Command injection in the `sqlite3` *shell*'s `.recover` output; the shell is not installed (machine-checked: `test_dockerfile_installs_no_sqlite3_shell`) and the shipped library contains no `.recover` code. Re-added 2026-12-16 per the 2026-11-06 drop note; expires 2027-03-16 |

**Trixie re-enumeration + perl-base elimination (2026-06-18).** The deployment image migrated from `python:3.13-slim-bookworm` to `python:3.13-slim-trixie` (Debian 13.5). The ledger was rebuilt from first principles: the runtime image's OS layer was built and scanned with the gate's own trivy 0.70.0, and each finding cross-checked against the Debian Security Tracker. Six bookworm-era acceptances were **dropped, not carried inert**, because they are gone or no longer CRITICAL/HIGH on trixie — CVE-2023-45853 (zlib, resolved in trixie `1:1.3.dfsg-2`) and CVE-2025-7458 (SQLite, resolved in trixie `3.42.0-1`) are fixed by trixie's newer packages; CVE-2025-59375 / CVE-2026-25210 / CVE-2026-45186 (expat) drop because `libexpat1` is not an installed dpkg package in the trixie image, so trivy reports no OS-level expat finding (the Python `pyexpat` path remains defusedxml-hardened); and CVE-2026-48959 (perl-base) is no longer a CRITICAL/HIGH finding under the current vuln DB. That left 8. Then **`perl-base` was eliminated, not accepted**: it is a Debian-essential package carrying 5 of those 8 — both CRITICALs (CVE-2026-8376, CVE-2026-42496) plus CVE-2026-42497 / CVE-2026-48962 / CVE-2026-9538 — but nothing in the runtime needs Perl, so the Dockerfile purges `perl-base` and its `adduser` consumer right after the apt upgrade (verified on the built image: the interpreter, `sqlite3`, `pip` and `useradd` all work without it, and trivy then reports the 5 CVEs gone). Accepted count: **14 → 8 → 3 (Critical 4 → 2 → 0, High 10 → 6 → 3)**. The three retained entries each suppress a real, currently-present trixie finding (verified 1:1 against the built-image scan — no inert entries).

**Mesa GL stack — eliminated, not accepted (carried forward).** CVE-2026-40393 was installed only as OpenCV's `libGL` import dependency, but Mercury depends on `opencv-python-headless` — whose `cv2` extension links no `libGL` (verified: the wheel's `cv2.*.so` shows zero GL linkage) — and makes no `cv2` GUI calls, so the Dockerfile no longer installs `libgl1-mesa-glx`. The package and its CVE are absent from the image; the blocking Trivy gate (`ignore-unfixed: false`) re-verifies this on every build, failing loudly if the package ever reappears.

**3.14 re-enumeration (2026-06-30).** After the `python:3.13-slim-trixie` → `python:3.14-slim-trixie` base-image bump, the ledger was re-enumerated with the gate's own trivy 0.70.0. The SQLite FTS5 pair (CVE-2026-11822 / CVE-2026-11824) was re-scored by the upstream vendor from HIGH to MEDIUM — still present in `libsqlite3-0 3.46.1-7+deb13u1` with no upstream fix, but out of scope for the CRITICAL/HIGH blocking gate, so the entries were dropped (to be re-added, not silently ignored, should a future re-scoring raise them back). The unfixed acl/attr pair (CVE-2026-54369 / CVE-2026-54371) entered the ledger with the rationale in the table above. Accepted count: 3 → 3 (Critical 0, High 3); the subsequent 2026-07-09 `util-linux` addition (below) raised it to 4 (Critical 0, High 4).

**gzip + glib — eliminated, not accepted (2026-07-02).** The vulnerability DB published four new unfixed CRITICAL/HIGH findings against the image: `gzip` CVE-2026-41992 (High — LZH-decompression buffer overflow) and `libglib2.0-0t64` CVE-2026-58016 (Critical) / CVE-2026-58014 / CVE-2026-58015 (High), none with a trixie fix. Both packages turned out to be removable rather than acceptable: `libglib2.0-0` was carried only as cv2's historical `libgthread-2.0` import dependency, but the shipped `opencv-python-headless` wheel (≥ 4.13) vendors its media stack and links no glib library at all (verified via `readelf` on the wheel's `cv2.abi3.so` and a cv2 import + image-op run on a glib-less trixie base), so the Dockerfile no longer installs it; `gzip` is Debian-essential but has no runtime consumer (CPython's `gzip`/`zlib` modules use the linked `libz`, never the binary; dpkg/apt decompress internally; nothing runs `tar -z`), so the Dockerfile purges it alongside `perl-base` (verified post-purge: `apt-get update`/`install`/`upgrade`, `dpkg`, and a Python `gzip` round-trip all work). All four CVEs are gone from the image; the accepted count stays **3 (0 Critical, 3 High)** at this point.

**pip — eliminated from the runtime image, not accepted (2026-08-03).** The blocking container gate reported two HIGH findings — `msgpack 1.1.2` (GHSA-6v7p-g79w-8964) and `setuptools 70.3.0` (CVE-2025-47273) — under an aggregate `Python` target while every installed `*.dist-info` scanned clean and the venv's real msgpack/setuptools sat above their floors (1.2.1 / 83.0.0). The findings trace to pip itself: pip 26.x vendors private copies of both libraries under `pip/_vendor` and documents them in a PEP 770 CycloneDX SBOM (`pip/_vendor/bom.cdx.json`) that Trivy parses as a third-party SBOM — the scan's two `Third-party SBOM` warnings are the image's two pip installations (venv and `/usr/local`). No pip release with fixed vendored copies exists and the vendored copies cannot be upgraded independently, but the runtime container never installs packages, so pip is build tooling, not a runtime dependency. Both pip copies are now removed — the venv's at the end of the builder stage (before the venv is copied out, so no runtime layer ever carries it), the base image's in the runtime stage together with the bundled `ensurepip` wheels that could re-seed one — and the Dockerfile proves absence with negative-import probes plus on-disk probes for the dist-info metadata and the vendored SBOM. This also retires the pip CVE family (CVE-2025-8869, CVE-2026-1703, CVE-2026-6357) by elimination rather than upgrade. Reproduced end-to-end before shipping: a venv with pip 26.2 scans to exactly the two findings under trivy 0.70.0; the same venv with pip removed and floors held scans clean.

**util-linux — accepted, not eliminated (2026-07-09).** The vulnerability DB published CVE-2026-53615 (High) against the `util-linux` family (`bsdutils`/`libblkid1`/`libmount1`/`libuuid1`/`login`/`mount`/`util-linux` 2.41-5): an integer overflow in `libblkid`'s MS-DOS partition-table parser (`libblkid/src/partitions/dos.c`), Debian trixie status "open" with no fixed version published. Unlike gzip/glib, `util-linux` is genuinely irreducible — it is Debian-essential (`mount`/`login` back the base image, and `libuuid1`/`libblkid1` back CPython and `coreutils`), so it cannot be purged without breaking the image's own toolchain. The parse path is reachable only when a *privileged* caller probes an attacker-crafted block device or disk image; the container runs non-root UID 1000 with SUID/SGID stripped and never probes block devices, so the finding was accepted as a time-boxed, enumerated entry (`exp:2026-10-07`) rather than eliminated. Accepted count: **3 → 4 (0 Critical, 4 High)**.

**2026-12-16 re-review — two newly published findings accepted; one is the predicted CVE-2026-119586 return.** The blocking `Container Security Scan (Trivy)` went red with no Dockerfile or dependency change: the vulnerability DB had published CVE-2026-91094 (`dpkg 1.22.22`) and re-reported CVE-2026-119586, now HIGH against the fixed-in-place `libsqlite3-0 3.54.1-2`. The Debian Security Tracker lists both as vulnerable in trixie with no deb13 fix, fixed only in forky/sid (`dpkg 1.23.12`, `sqlite3 3.55.0-1`). Neither sid build is taken in place, because in both cases the vulnerable code is not in the image: the dpkg flaw is a symlink traversal in `dpkg-source`'s "3.0 (quilt)" unpack path (`dpkg-dev`/`libdpkg-perl`, neither installed; the flagged Essential `dpkg` binary package carries no source-unpack code), and the sqlite flaw is in the uninstalled `sqlite3` shell's `.recover` command, so installing sid's builds would change the scanner's key, not the image's exposure. CVE-2026-119586 was re-added rather than silently dropped, exactly as the 2026-11-06 note below requires. Both acceptance conditions are machine-checked (`test_dockerfile_installs_no_dpkg_source_tooling`, `test_dockerfile_installs_no_sqlite3_shell`). Accepted count: **5 → 7 (0 Critical, 7 High)**.

**2026-11-06 — eight acceptances removed: seven fixed in place, one inert.** The same day the three findings below were accepted, they and four older acceptances were remediated instead. Debian unstable carries fixed builds of `zlib1g`, `libsqlite3-0`, `libacl1` and `libsystemd0`/`libudev1`, each depending on `libc6` alone; the runtime stage now installs them from a pinned snapshot (see *Fixed in Place* above), so CVE-2026-76844, CVE-2026-85091, CVE-2026-119373, CVE-2026-119374, CVE-2026-119379, CVE-2026-54369 and CVE-2026-16742 are no longer in the image. CVE-2026-119586 was dropped as inert: the current DB reports it against no package in the image at any severity, so the entry suppressed nothing. *Correction to the 2026-11-05 entry below:* it measured, correctly, that sid's fixed zlib still produced the Trivy finding, and concluded that suite-mixing was therefore "ineffective". Installing the fixed build does remove the vulnerability; it only cannot change Trivy's reading of a release-13 advisory, which a version-exact ignore policy addresses without accepting vulnerable code. Accepted count: **13 → 5 (0 Critical, 5 High)**.

**2026-12-03 — the OpenSSL acceptance withdrawn: both QUIC CVEs fixed in place.** The blocking container gates went red on a newly published OpenSSL finding, CVE-2026-107494 (QUIC peers can queue unbounded `RETIRE_CONNECTION_ID` frames → OOM; OpenSSL advisory 20261124), named by the `security.yml` table scan against `libssl3t64`, `openssl` and `openssl-provider-legacy`. The Debian Security Tracker now lists trixie as `<postponed>` and sid `3.6.5-2` as **fixed for both it and CVE-2026-124709**, with dependencies trixie satisfies (`libc6 >= 2.38`, `libzstd1 >= 1.5.5`, `zlib1g`) and the same `libssl.so.3`/`libcrypto.so.3` sonames. Per the ledger's rules a fixable CVE is not accepted, so both are fixed in place from a second pinned snapshot (unstable's systemd had moved to a release candidate by then, so the existing timestamp could not carry the OpenSSL build). Measured on the rebuilt runtime OS layer: apt reports `8 upgraded, 0 newly installed`; CPython loads `OpenSSL 3.6.5`; a TLS 1.3 round-trip with certificate verification succeeds and an untrusted certificate is rejected; and the CI-pinned trivy 0.70.0 scans it to 0 CRITICAL/HIGH findings, while the unmodified base still fails on both CVEs. Accepted count: **6 → 5 (0 Critical, 5 High)**.

**2026-11-21 re-review — one newly published OpenSSL finding accepted after both remediation routes were checked and found closed.** The blocking Docker Build gate went red between a green scan at 10:21Z (vulnerability DB cached at 04:52Z) and a red one at 10:55Z (fresh DB) with no Dockerfile or dependency change. The SARIF gate names no finding in its log, so the built image's package set (the pinned base's packages with the build log's recorded upgrades and removals) was re-scanned offline with the CI-pinned trivy 0.70.0 under the same ledger and policy: exactly one finding, CVE-2026-124709, against the three binary packages of source `openssl` (3.5.9-1~deb13u1 — the version the image's own `apt-get upgrade` installs). The Debian Security Tracker lists every suite as vulnerable, so there is nothing to upgrade to and nothing to pin from unstable; the packages are irreducible (CPython's `ssl`/`hashlib` and apt link `libssl3t64`). The flaw lives in OpenSSL's QUIC *server*, which nothing in the image runs; the acceptance conditions are machine-checked (see the table above). The failing job now prints the gate's own scan as a table whenever it goes red, so the next DB-published finding names itself in the log instead of needing offline reconstruction. Accepted count: **5 → 6 (0 Critical, 6 High)**.

**2026-11-06 re-review — three newly published findings accepted; the Security workflow on main caught them.** *[Superseded the same day by the fixed-in-place removal above.]* Hours after #399 merged, the scheduled `Security` run on `main` went red on `Container Security Scan (Trivy)` against an unchanged Dockerfile: the vulnerability DB had published CVE-2026-119374 and CVE-2026-119379 against `libsqlite3-0` and CVE-2026-85091 against `zlib1g`. Worth noting how it surfaced — the commit's own check-runs read 58/58 green, because the failing run was a separate workflow run not attached to that commit's check list, so a commit-level green is not evidence that `main` is green. All three are `vulnerable` in bookworm, trixie **and forky** on the Debian tracker, with only sid fixed, so there is no trixie version to upgrade to; and the measurement recorded for CVE-2026-76844 applies unchanged, since a release-13 advisory with no fixed version makes Trivy mark every installed version `affected`. Both packages stay irreducible. Reachability was verified per CVE rather than assumed — including a symbol audit of every native library in the environment, which found zero importers of the session extension and exactly one importer of the `gz*` layer (cv2's FileStorage persistence, which nothing in Mercury invokes), correcting the earlier "no caller in the image" wording — and reproduced locally with the CI-pinned trivy 0.70.0 against a Debian 13.7 dpkg manifest at the exact versions CI reported: the five findings appear without the ledger, the three new entries clear the gate, and removing any one of them fails it again. Accepted count: **10 → 13 (0 Critical, 13 High)**.

**2026-11-05 re-review — one new zlib finding accepted after both remediation routes were measured and found ineffective.** The blocking container gate went red between a green run on `main` at 06:27Z and a push at 20:17Z with no Dockerfile or dependency change: the vulnerability DB had published CVE-2026-76844 against `zlib1g 1:1.3.dfsg+really1.3.1-1`. It is a real heap overflow — a failed `write()` leaves `strm.next_in` stale and a later `gz*` write call writes past the allocation (`gzwrite.c`; fixed upstream by `madler/zlib@df84af25`, after 1.3.2) — and NVD confirms the zlib attribution. The Debian Security Tracker lists bookworm, trixie and forky as `vulnerable` with **no fixed version**; only sid is `fixed`. Both remediation routes were tried with the CI-pinned trivy 0.70.0 against a Debian 13.7 dpkg manifest rather than reasoned about: **upgrading does not clear the gate** — because the release-13 advisory carries no fixed version, Trivy marks every installed version `affected`, and sid's *fixed* `1:1.3.dfsg+really1.3.2-4` reproduces the same HIGH finding, which rules out suite-mixing, trixie-backports (same vulnerable version) and a from-source rebuild on effectiveness, not merely on risk; and **elimination is impossible** — `libz.so.1` is in the NEEDED list of the CPython interpreter binary itself, not just the `zlib` extension module, so purging `zlib1g` stops `python3` from starting. The vulnerable `gz*` stream API has no first-party caller, and the conditions that rationale rests on are enforced by the zlib acceptance-condition test (retired 2026-11-06, when the CVE was fixed in place; see git history). *[Corrected in the 2026-11-06 re-review: a symbol audit of every native library found one in-process binder of the `gz*` layer, cv2's FileStorage persistence, which nothing in Mercury invokes; the claim as originally written was wider than the evidence, and the audit that found the binder is now part of the acceptance test.]* Noted while reproducing: trivy 0.70.0's DB attaches the wrong *Title* to this ID (it prints a `webpack-dev-middleware` path-traversal summary); the package, release and status mapping are correct, and the mislabel is recorded in the ledger so a future reviewer reading the CI log is not misled. Accepted count: **9 → 10 (0 Critical, 10 High)**.

**2026-11-01 re-review — two new sqlite3 findings accepted, acceptance conditions machine-checked.** The Docker Build gate went red between two pushes on the same day with no Dockerfile or dependency change; the vulnerability DB had published CVE-2026-119373 and CVE-2026-119586 against `libsqlite3-0 3.46.1-7+deb13u2`. A dispatched `security.yml` run (41335629579, table format) reproduced the SARIF gate's failure exactly, and the Debian Security Tracker lists both as "vulnerable" in every suite including sid (the upstream fix is SQLite 3.54.0). Neither is eliminable: `libsqlite3-0` is the backend of CPython's `_sqlite3` module, which the shipped API uses. Neither is reachable: one lives in the FTS5 extension, which Mercury never instantiates and which no request content can address (fixed statements, bound parameters); the other lives in the `sqlite3` command-line shell, which the image does not install. Both entered the ledger with that rationale, and the two conditions the rationale rests on (no FTS table in `src/`, no `sqlite3` CLI installed by the Dockerfile) are enforced by the sqlite acceptance-condition test (retired 2026-11-06, when the CVEs were fixed in place; see git history), so the acceptance fails loudly if either changes. Accepted count: **7 → 9 (0 Critical, 9 High)**.

**2026-09-27 re-review — expired entries renewed, five new findings accepted, `mount` eliminated.** The scheduled Security run failed on `main`: the ncurses acceptance had expired (2026-09-16) and the vulnerability DB had published five new unfixed HIGH findings against Debian 13.7 — CVE-2026-76642 / CVE-2026-78408 / CVE-2026-78409 / CVE-2026-78410 (`util-linux`) and CVE-2026-16742 (`systemd`). The runtime stage's OS layer was rebuilt and scanned with trivy 0.70.0, reproducing the CI failure exactly, and every finding was checked against the Debian Security Tracker (all trixie `<no-dsa>`, "Minor issue"). Removable before acceptable: `mount` has no reverse dependency and ships the SUID `mount(8)` entry point of three of the util-linux CVEs, so the Dockerfile now purges it (verified: `apt-get update`/`install`, `dpkg --audit`, `useradd` and the CPython `uuid`/`gzip`/`ssl`/`sqlite3`/`readline`/`curses` modules all work without it). The rest are irreducible and entered the ledger with the rationale above; ncurses and acl were re-reviewed and renewed to 2026-12-26. Two entries were **dropped, not carried inert**: CVE-2026-53615 is fixed in trixie `util-linux 2.41.5-0+deb13u1` (installed by the runtime `apt-get upgrade`), and CVE-2026-54371 (`libattr1`) was re-scored HIGH → MEDIUM, out of scope for the CRITICAL/HIGH gate (to be re-added should it return to HIGH). Verified: with the old ledger the rebuilt layer fails the gate (exit 1); with the new ledger it reports 0 unaccepted CRITICAL/HIGH findings. Accepted count: **4 → 7 (0 Critical, 7 High)**.

The bookworm-era ledger evolution (the 2026-06-10 first-enforced-gate enumeration, the 2026-06-13 SQLite FTS5 additions, and the 2026-06-15 mesa elimination) is preserved in commit history and the CHANGELOG; it is superseded as the live posture by the 2026-06-30 trixie/3.14 re-enumeration, the 2026-07-02 eliminations, the 2026-07-09 `util-linux` addition, and the 2026-09-27 re-review above.

### Vulnerability Assessment Process

All vulnerabilities undergo the following assessment:

1. **Severity Analysis**: CVSS score and attack vector evaluation
2. **Applicability Check**: Does the vulnerability affect Mercury Agent's use case?
3. **Mitigation Review**: What controls are in place to reduce risk?
4. **Documentation**: Justification recorded in [`.trivyignore`](.trivyignore) (machine-enforced) and the table above
5. **Quarterly Review**: Enforced mechanically — every ledger entry carries a 90-day `exp:` date and the gate fails on expiry until re-reviewed

### Container Security Hardening

Mercury Agent's Docker container implements defense-in-depth:

- **Multi-stage Build**: Separates build and runtime environments
- **Non-root User**: Application runs as `mercuryagent` (UID 1000)
- **SUID/SGID Removal**: All setuid/setgid bits removed from binaries
- **Minimal Packages**: Only essential runtime dependencies installed
- **Clean Filesystem**: No package caches or temporary files retained

### Unresolved Vulnerabilities

Accepted risks are re-reviewed at most every 90 days, enforced by the `exp:` dates in [`.trivyignore`](.trivyignore). As of the 2026-12-03 re-review, documented acceptances are 5 CVEs (0 Critical, 5 High) in `ncurses` and `util-linux` — Debian trixie packages linked by bash and CPython whose fixed builds need a newer glibc than trixie ships, none on an untrusted-input path in the shipped API. Nine further trixie no-fix CVEs are remediated by fixed-in-place builds, not accepted (see *Fixed in Place*). The ledger file and the table above are the complete record.

### Two-Tier Dependency-CVE Coverage

Mercury Agent runs **two complementary CVE gates** on every PR:

| Tier | Tool | Scope | Source of truth |
|------|------|-------|-----------------|
| Python-package | `safety check` + `pip-audit` | Editable install (`pip install -e ".[api]"`) | [`.safety-policy.yml`](.safety-policy.yml) (every severity reported, unscored and unpinned findings included, nothing accepted; an exception needs a reason and an expiry at most 90 days out) + [CHANGELOG.md](CHANGELOG.md) (per-CVE rationale under the dated security entries) |
| Deployment-image | Trivy | Built Docker image (full runtime + OS) | [`.trivyignore`](.trivyignore) (enumerated, expiring acceptances) + [`trivy-fixed-in-place.rego`](trivy-fixed-in-place.rego) (version-exact, fixed-in-place only) + the gate configuration in `.github/workflows/{ci,security}.yml` |

Both gates must be GREEN for any PR to merge. The Python-package gate
runs with **zero risk acceptance**: `.safety-policy.yml` accepts nothing
(`tests/security/test_safety_policy.py` pins that) and no `--ignore` /
`--ignore-vuln` flags are wired into either CI workflow. Findings are remediated by upgrade, isolation, or native
re-implementation — see the entries dated 2026-05-20 in `docs/changelog/CHANGELOG-pre-3.0.md`
("Permanent supply-chain remediations") for the current
remediation ledger. The deployment-image gate blocks every fixable
CRITICAL/HIGH finding and every unfixed finding not enumerated in
[`.trivyignore`](.trivyignore) (6 CVEs, expiring 2026-12-26 — the gate
fails on expiry until they are re-reviewed); the fixed-in-place exceptions
in [`trivy-fixed-in-place.rego`](trivy-fixed-in-place.rego) match only the
exact fixed versions the image installs.

## Security Assessment Posture

Mercury Agent's security analysis is automated and self-assessed:

- **Automated Scanning**: Security scans run on every pull request and push — bandit, safety, pip-audit and the blocking Semgrep gate in `ci.yml`; Trivy and CodeQL in `security.yml` — plus a weekly scheduled run (`.github/workflows/security.yml`, Sundays 00:00 UTC) and the weekly OpenSSF Scorecard run (`.github/workflows/scorecard.yml`)
- **Dependency Audits**: Dependabot weekly update checks plus the two-tier CVE gates described below
- **Code Reviews**: Human-authored changes require pull-request review before merge; Dependabot patch/minor updates auto-merge behind the full CI gate set, majors are held for a human

Mercury Agent has **not** been externally audited or penetration-tested. Production deployments requiring assurance beyond self-assessment must commission an independent security review (see "Important Security Considerations" above and the README status line: Research-grade | Community-tested | Not externally audited).

**Scheduled external review**: an independent third-party security review (covering Mercury Agent and the AMA Cryptography native backend) is planned as a pre-1.0-production milestone. Until that review completes and its findings are published here, the posture above stands — treat every release as self-assessed only. This section will be updated with the reviewer, scope, and report reference when the engagement is scheduled.

## Compliance

Mercury Agent is designed with compliance in mind:

- **OWASP**: Follows OWASP Top 10 security guidelines
- **CWE**: Addresses Common Weakness Enumeration patterns
- **NIST CSF 2.0**: First-party integrator at
  `omni_mercury_engine.compliance.nist_csf_integrator` covers all six
  core functions (GOVERN, IDENTIFY, PROTECT, DETECT, RESPOND, RECOVER),
  22 categories, and 106+ subcategories. The fetcher hits the live
  NIST CSRC reference endpoint with a 7-day on-disk cache so
  assessments reflect the authoritative subcategory tree, not a
  hard-coded snapshot. See
  [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md).
- **FIRST.org / CISA TLP 2.0**: First-party handler at
  `omni_mercury_engine.compliance.tlp_handler` implements the full
  five-label, four-colour ladder (CLEAR / GREEN / AMBER / AMBER+STRICT / RED) for
  every Mercury output, including watermarking and export metadata.
- **OSHA / eCFR**: First-party detector at
  `omni_mercury_engine.compliance.osha_anomaly` covers 12 hazard
  categories × 6 industry sectors with CFR citations and a NWS
  Rothfusz heat-index regression (the upstream simplified
  ``T + 0.5·RH`` heuristic over-reported by ~8 °F at high humidity and
  under-reported at low humidity — both directions removed in the
  port).

### Hard-gate boundary contract

Every public boundary surface
(`OmniMercuryEngine.detect_with_fusion[_calibrated]`,
`CognitiveOrchestrator.analyze`, `NeuroSymbolicHub.predict`) runs **two
independent mandatory hard gates**: the harm-uplift gate
(`cognitive/decision_gate.py`), which reads the caller's whole request and
payload, and σ_Immutable (configuration integrity). Each raises
`EthicalConstraintViolationError(check=…)` on failure. The `check=` codes
these two raise are `"harm_uplift"`, `"sigma_immutable"` and
`"gosnn_unavailable"`.

What can turn a gate off, in full. The harm-uplift gate: nothing. It reads no
flag, environment variable or argument that skips it. σ_Immutable: one
module-level flag, `omni_mercury_engine.engine._GOSNN_TESTING_BYPASS`, which is
`False` unless a unit test sets it and which leaves the harm-uplift gate
running; a deployment must check that it is `False`
([`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)). Outside these three surfaces, a
reasoning backend constructed with `ethics_enabled=False` runs neither gate on
what it generates; the default is `True`.

How the harm-uplift gate reads a long input: the bounded description of the
decision when that holds everything the caller said, otherwise all of the
text in overlapping passages of 4,096 characters, each opening with the
request when the request is short. A hazard and an intent are paired when one
passage holds both; in a single text they are not paired across more than a
passage. Past 1,048,576 characters of text the decision is refused unread
(`details["reason"] == "unassessable"`, HTTP 413 on the detection and
assessment routes).

An uploaded artifact passes the harm-uplift gate twice. Artifact review
(`omni_mercury_engine.review`) runs it over the upload itself — a document's
text and the upload's name — before measuring anything (`check="harm_uplift"`;
the review's text bound, 1,000,000 characters, sits under what the gate reads,
so a document is read whole or refused), and then scores through
`detect_with_fusion`, where both gates run again over the numeric matrix.

The benevolence score is **advisory**: it is computed, logged and attached to
the verdict, and it decides nothing. This section said until 2026-11-18 that a
`Benevolence (>= 0.99)` gate was one of the two. That bar was removed
(`CAPABILITY_MATRIX.md` §6 gives the reason) and these boundaries no longer
raise `check="benevolence"`; its one remaining enforcing use is the assessment
purpose screen (`assessment/policy.py`). See [`ARCHITECTURE.md`](ARCHITECTURE.md) §"Dual-Gate Hard Ethical
Enforcement" and [`docs/MIGRATION-1.6-to-1.7.md`](docs/MIGRATION-1.6-to-1.7.md) §2 for the history.

**σ_Immutable artifact dependency (fail-closed).** The σ_Immutable gate
depends on three artifacts shipped inside the package
(`[tool.setuptools.package-data]`): the trained network weights
(`security/sigma_immutable_weights.pt`), the labelled training corpus
(`security/sigma_immutable_corpus.json`), and its detached
Ed25519 + ML-DSA-65 signatures (`security/sigma_immutable_corpus.sig.json`),
verified on first gate construction. If the weights are missing or torch is
unavailable, every gated boundary raises `check="gosnn_unavailable"`; if the
corpus is missing, tampered, or its signatures do not verify, every gated
boundary raises `check="sigma_immutable"` — there is no advisory fallback in
either case. Regenerate the artifacts with
`python scripts/train_sigma_immutable.py` (which re-signs the corpus).
Independent of these artifacts, the deterministic critical-ethical floor
(`SigmaImmutableGate.enforce_ethical_floor`) remains the authoritative
gate — the learned score is advisory (synthetic-trained; see
`docs/DORMANCY_LEDGER.md`), and shipping the artifacts does not weaken the
fail-closed contract or the floor's authority.

### Production-mode primitive (`MERCURY_ENV`)

`omni_mercury_engine._env` exposes the canonical environment-mode flag
`MERCURY_ENV` (`development` default, `production`) plus shared
fail-closed helpers (`get_mercury_env`, `is_production`,
`require_real_component`, `MercuryProductionConfigError`). The flag is
orthogonal to `AMA_REQUIRE_REAL_PQC`; production deployments typically
set both. An unknown value (e.g. `MERCURY_ENV=prod`) raises
`MercuryProductionConfigError` at first read, by design — typos in
deployment configuration must be loud.

## Contact

- **Operations & Security**: steel.sa.llc@mercuryagent.global
- **General Inquiries & Support**: contact@mercuryagent.global
- **GitHub Issues**: For non-sensitive security discussions

## Acknowledgments

We thank the security researchers who have helped improve Mercury Agent's security. Contributors will be acknowledged here with their permission.

---

*Last Updated: 2026-11-19*
*Version: 3.1.0*

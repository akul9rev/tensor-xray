# Security Policy

Tensor X-Ray is designed to inspect untrusted header structures safely without executing model code or deserializing pickles.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on the repository rather than opening a public issue. Include:

- Affected version (`txray --version`)
- Minimal synthetic reproduction (never upload private weights or tokens)
- Expected vs. actual behavior

## Security Design Notes

- Header and index reads are bounded at 16 MiB and validate contiguity, duplicate JSON keys, non-standard JSON constants, and bounded tensor shape products.
- Local shard paths must resolve to regular files in the same directory as the index (no traversal or Windows reserved device names).
- `adapter_config.json` regex pattern keys (`rank_pattern`, `alpha_pattern`) are length-capped and screened against nested-quantifier ReDoS patterns.
- `HF_TOKEN` is sent only over HTTPS to `huggingface.co` / `hf.co` hosts, stripped on cross-origin redirects, and HTTPS-to-HTTP redirects are refused for authenticated requests.
- Truncated or closing HTTP responses on retries/probes evict their pooled keep-alive socket to prevent connection desynchronization.
- Terminal output escapes ASCII/C1 and Unicode BiDi override/isolate control characters and disables Rich markup parsing.

## Deployment Note (SSRF)

As a local CLI and library, Tensor X-Ray connects directly to user-supplied HTTP/HTTPS URLs. If you embed it in a multi-tenant web service or API, enforce your own URL allowlist and block egress to private/loopback/link-local IP ranges before calling `inspect()` or `load_adapter_config()`.

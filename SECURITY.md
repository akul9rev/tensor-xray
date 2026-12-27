# Security Policy

Tensor X-Ray is designed to inspect untrusted header structures safely without executing model code or deserializing pickles.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on the repository rather than opening a public issue. Include:

- Affected version (`txray --version`)
- Minimal synthetic reproduction (never upload private weights or tokens)
- Expected vs. actual behavior

## Security Design Notes

- Header and index reads are bounded at 16 MiB and validate contiguity, duplicate JSON keys, and non-standard JSON constants.
- Local shard paths must resolve to regular files in the same directory as the index (no traversal or Windows reserved device names).
- `HF_TOKEN` is sent only over HTTPS to `huggingface.co` / `hf.co` hosts, stripped on cross-origin redirects, and HTTPS-to-HTTP redirects are refused for authenticated requests.
- Terminal output escapes ASCII/C1 control characters and disables Rich markup parsing.

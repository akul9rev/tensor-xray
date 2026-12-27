# Changelog

All notable changes to Tensor X-Ray are documented in this file.

## 0.1.0a7 (release candidate)

### Fixed
- **P1 — Unexpected target-module coverage:** `checks._plan_merge()` now validates every saved LoRA pair against the complete declared `target_modules` specification (both list and regex forms), emitting `unexpected_target_layer` warnings for undeclared or contradictory module types (exit `1` under `--strict`).
- **P2 — Nested numbered architectures:** Updated `AdapterConfig._layer_selected_status()` to use greedy `re.match(r"(?:.*\.)?[^.]+\.(\d+)\.", key)` matching PEFT `check_target_module_exists()` for nested containers such as `encoder.layers.0.units.1.proj` (while preserving top-level `stages.0.proj` and empty `layers_to_transform=[]` behavior).
- **P2 — Invalid target/exclusion regex validation:** Validated `target_modules` and `exclude_modules` regex syntax and ReDoS safety during `load_adapter_config()`, raising `ValueError` (CLI exit `2` with JSON error) instead of silently disabling coverage checks.
- **Minor hardening:** Handled non-numeric ports cleanly in `header._redact_url()`, rejected control characters in `resolve_source("hf:...")` before stripping whitespace, refreshed `assets/demo.gif` to `v0.1.0a7`, and documented supported PEFT `0.15.2` coverage in `README.md`.

## 0.1.0a6 (2026-12-28)

### Fixed
- **P1 — PEFT layer-selection compatibility:** Updated `AdapterConfig._layer_selected_status()` to match PEFT `check_target_module_exists()` semantics: treats empty `layers_to_transform=[]` as unrestricted, matches custom container names (e.g., `stages.0.proj`) when `layers_pattern` is omitted, and reports `inconclusive_coverage` warnings when layer indices cannot be determined.
- **P2 — Bidirectional target coverage:** `checks._plan_merge()` now validates saved LoRA pairs against `exclude_modules` and `layers_to_transform` in both directions, emitting `unexpected_target_layer` warnings for contradicting updates (exit `1` under `--strict`) while preserving intentional partial training and exact `target_modules` overrides.
- **P2 — Lazy tied parameters:** Guarded `verify_load()` tied-weight diagnostics with `_is_lazy_tensor()` before inspecting `.shape` or storage, eliminating `RuntimeError` on uninitialized `LazyLinear`/`UninitializedParameter` pairs.
- **P2 — Sparse tied parameters:** Guarded `.data_ptr()` in `verify_load()` tied-weight diagnostics behind `layout == torch.strided`, returning a structured `untied` note instead of `RuntimeError`.
- **P3 — Empty & meta storage-sharing diagnostics:** Stopped reporting `"tensors share storage"` for zero-element or meta-device tensors (requires `numel() > 0` and non-zero matching `data_ptr()` on materialized strided tensors).

## 0.1.0a5 (2026-12-28)

### Fixed
- **P0 — PEFT pattern precedence:** Updated `AdapterConfig._lookup_pattern()` to match PEFT 0.15.2 `get_pattern_key()` first-match insertion order instead of prioritizing exact matches over earlier patterns (fixes overlapping `alpha_pattern`/`rank_pattern` approving doubled merges and rejecting valid merges).
- **P1 — `verify_load()` crashes on non-tensor extra state, sparse tensors, and quantized tensors:** Added explicit `unsupported_state`, `unsupported_layout`, and `unsupported_quantized` warnings (and `layout` errors on type/layout/quantization mismatches) instead of `AttributeError`/`NotImplementedError`.
- **P2 — Complex tensor diagnostics:** Preserved imaginary components in `runtime._compute_diff_metrics()` using `complex128` magnitude math (fixes `max_abs_diff=0`/`mismatched_pct=0` and PyTorch `ComplexWarning`).
- **P2 — PEFT `modules_to_save` and `bias` verification:** Mapped real PEFT `modules_to_save` weights/biases and `bias="all"` trained biases (including `.base_layer.bias` and `.modules_to_save.<adapter>.`) in `checks._plan_merge()` and verified them **directly** against the saved adapter tensors inside `verify_merge()` (valid merges pass cleanly with 0 errors/warnings; omitted or corrupted trained heads/biases fail with `values` errors).
- **HIGH — Conflicting overlapping PEFT patterns:** Added `AdapterConfig.overlapping_matches()` and `pattern_conflicts()` to emit explicit `ambiguous_pattern` warnings when overlapping `alpha_pattern`/`rank_pattern` keys assign conflicting values (since PEFT `save_pretrained()` reorders keys during serialization). Under `--strict`, conflicts fail until disambiguated with explicit `--scale` or non-overlapping patterns.
- Added `dependency-audit` (`pip-audit`) job to `.github/workflows/tests.yml` scanning resolved `.[cli,verify]` dependencies.
- **HIGH — Adapter completeness validation:** `checks._plan_merge()` now validates expected `modules_to_save` and `bias="all"` tensors against the base checkpoint and reports `incomplete_adapter` errors when any expected trained head or bias tensor is missing from the adapter (preventing silent exit `0` under both default and `--strict` modes).
- **MEDIUM — Nested `modules_to_save` and combined `modules_to_save` + `bias="all"` support:** Added dot-boundary matching for nested sequential heads, handled PEFT `ModulesToSaveWrapper` `.original_module.` backups (skipped in favor of trained copies), and reconciled canonical + `.modules_to_save.` aliases without false `duplicate_target` / `target` errors.
- **Full-audit hardening:** Verified consistency between canonical `modules_to_save` keys and `.modules_to_save.` wrapper aliases in `verify_merge()`, restricted `adapter_config.json` `bias` strictly to `{"none", "all", "lora_only"}`, redacted URL query/fragment/userinfo from HTTP and config errors (`_redact_url()`), explicitly rejected CRLF/control characters in HTTP redirect `Location` headers, and capped remote shard `max_workers` at `32`.
- **P1 — Missing all LoRA pairs with saved extras:** `checks._plan_merge()` now emits a `no_pairs` error whenever `target_modules`, `peft_type="LORA"`, or `r` expects LoRA A/B matrices and none are present, even when `modules_to_save` or trained bias tensors remain.
- **P1 — Per-layer LoRA coverage:** Added `exclude_modules`, `layers_to_transform`, and `layers_pattern` parsing and `AdapterConfig.expects_lora_module()` so `checks._plan_merge()` flags missing targeted layers (`missing_target_layer` warning, exit `1` under `--strict`) without false positives on intentionally restricted layer selections.
- **P2 — Lazy PyTorch modules:** Guarded `runtime._compare()` with `torch.nn.parameter.is_lazy()` before accessing `.shape` so `LazyLinear`, `LazyBatchNorm1d`, and uninitialized checkpoint parameters return structured `uninitialized` findings instead of `RuntimeError`.
- Highlighted `--strict --rtol 0 --atol 0` exact verification in `README.md`.
- Included security hardening from commit `21e7fdc` (paren-depth ReDoS screening, `4,096`-entry pattern cap, URL CRLF rejection, unconditional `_abort_response()` keep-alive eviction, CI `-u -X faulthandler`, `upload-artifact`/`download-artifact` v7 SHAs, and absolute GitHub README links + ASCII diagram).
- Added scrubbing reminder to `.github/ISSUE_TEMPLATE/bug_report.md`.
- Hardened regex screening against ungrouped polynomial ReDoS, backreferences, lookarounds, and comments (`<= 3` total quantifiers, `<= 2` unbounded quantifiers, `<= 512`-char module regex limit, `<= 16,384` `target_modules`), restricted `HF_TOKEN` auth to default HTTPS port `443` without userinfo, rejected C0/C1 control characters in `is_url()` / `_auth_headers()`, blocked Windows `CONIN$`/`CONOUT$`/`COM0`/`LPT0` shard names, and added `NestedTensor` handling (`unsupported_layout` warning) in `verify_load()`.

## 0.1.0a4 (2026-12-27)

### Added
- `adapter_config.json` auto-discovery and loader (`load_adapter_config`, `discover_adapter_config`, `AdapterConfig`) supporting `use_rslora`, `rank_pattern`, `alpha_pattern`, `fan_in_fan_out`, `target_modules` (missing-target warnings), `modules_to_save`, and `use_dora` detection.
- Sharded local checkpoint support for `verify_merge` with LRU-bounded open file handles (`_CheckpointReader`).
- Hugging Face shorthand (`hf:org/repo` and `hf:org/repo@revision`), local directory auto-resolution, and `HF_TOKEN` support scoped strictly to Hugging Face hosts.
- Thread-local HTTP keep-alive connection pooling, bounded concurrent remote shard header fetching (`--workers`), `User-Agent`, and transient retry/backoff (`429`, `502`, `503`, `504`).
- Quantitative merge diagnostics (`max_abs_diff`, `max_rel_diff`, `max_ulp`, `mismatched_pct`, `update_ratio`) and explicit leftover unmerged LoRA tensor hints.
- Higham summand rounding-bound check for native BF16/FP16 merges (emits `rounding` warning instead of false-positive hard failure).
- Richer `verify_load` checks: `orphaned_optimizer_state`, `duplicate_optimizer_param`, and storage-aliasing note on `untied`.
- Enriched `txray inspect` output (total params, dtype breakdown, payload bytes, savings %, rough GiB memory estimates, `--summary`, `--all`, `--filter`, `--limit`), transfer stats on `diff`/`lora`, `--rtol`/`--atol`/`--adapter-config` on `merge`, global `--json`, and `--version`.
- Full type annotations and PEP 561 `py.typed` marker.
- GitHub Actions Windows unit tests, `mypy`, PyPI Trusted Publishing workflow (`release.yml`), issue/PR templates, and `SECURITY.md`.

### Fixed
- Eliminated false positives on valid native-dtype BF16/FP16 LoRA merges under hardcoded `1e-5`/`1e-6` tolerances.
- Fixed uppercase HTTP/HTTPS URL schemes falling through to local filesystem paths.
- Made `Content-Encoding: identity` check case-insensitive per RFC 9110.
- Rejected `bool` values passed as `scale`, `rtol`, or `atol`.
- Rejected non-standard JSON constants (`NaN`, `Infinity`, `-Infinity`) in headers and indexes.
- Replaced full `ascii()` quoting in Rich output with targeted control-character escaping.
- Reduced per-layer merge memory via in-place accumulation and lazy rounding diagnostics.
- Fixed false-negative pass on small representable BF16/FP16 skipped merges by detecting unchanged weights (`actual == base` while `expected != base`) before applying rounding tolerances.
- Fixed `discover_adapter_config` silently ignoring present but corrupted `adapter_config.json` files (now returns `None` only when absent / HTTP 404/410).
- Fixed invalid CLI flags / `argparse` errors emitting plain text instead of JSON when `--json` is specified.
- Distinguished borderline ~1 ULP native BF16/FP16 rounding loss (`rounding` warning) from genuine skipped merges (`values` error).
- Added strict type validation for `adapter_config.json` fields (e.g., rejecting `"use_rslora": "false"`).
- Added delta direction (`update_cosine`) and magnitude (`update_ratio`) checks inside `verify_merge` to catch reversed, doubled, and partially applied small BF16/FP16 updates, plus `--strict` CLI flag to fail on warnings.
- Restricted `HF_TOKEN` authentication strictly to HTTPS Hugging Face URLs and refused authenticated HTTPS-to-HTTP redirects.
- Validated 2D matrix dimensionality before indexing shapes in `checks._plan` (fixes `IndexError` on 0D/1D LoRA tensors).
- Fixed returned non-200 HTTP status handling (`404`/`410`/`403` in `load_adapter_config` and `405` HEAD-to-GET fallback in `_url_exists`).
- Applied `--summary`, `--filter`, and `--limit` consistently before rendering JSON/fallback/Rich output.
- Separated wheel vs. source-checkout quickstarts in `README.md`.
- Enforced CI, PEFT integration, and tag-version checks as required gates in `release.yml` before PyPI publishing.
- Caught spurious weight changes when the expected LoRA update is zero (`exp_norm == 0`) and reduced delta-check peak RAM via in-place subtraction.
- Fixed concurrent `_connection_scope()` socket cleanup race, bounded redirect/error body drains (64 KiB), evicted `Connection: close` sockets from pool, and closed remote `adapter_config.json` keep-alive sockets deterministically.
- Rejected `.`/`..` traversal segments in `hf:` shorthand while preserving `/` in branch refs (e.g. `refs/heads/main`).
- Added consistent transient retries on remote index JSON reads and validated `--limit >= 0` / `--workers >= 1`.
- Fixed in-place `sub_()` mutation of FP32/FP64 comparison tensors in `runtime._compare()`, restoring exact `max_rel_diff` and `update_ratio` diagnostics.
- Added per-element `lost_update_fraction` detection to catch 1–30% partial missing LoRA updates even when aggregate `cosine`/`ratio` pass.
- Made `_connection_scope()` detach tracked HTTP connections atomically under `_pool_lock` before closing outside the lock.
- Clarified in `README.md` that `--strict` promotes warnings to exit code 1 (does not enable exact zero tolerance).
- Added per-element `reversed_update_fraction`, `overapplied_update_fraction`, and `unexpected_update_fraction` checks to catch 1–10% localized doubled/reversed/unexpected updates, with explicit README note on approximate vs. exact (`--rtol 0 --atol 0`) mode.
- Improved Hugging Face shorthand error messages for HTTP `401`, `403`, and `429`/`5xx` (distinguishing auth/access/outage from missing checkpoints).
- Added friendly installation guidance (`pip install "tensor-xray[verify]"`) when optional verification dependencies are missing.
- Fixed `verify_load()` crashing with `NotImplementedError` on PyTorch FP8 tensors (e.g., `float8_e4m3fn`) by checking finiteness and diffs via `float32`/`uint8`.
- Added trillion-parameter (`T`) formatting in CLI `_fmt_params()`.
- Fixed false positives on equivalent FP32 merges (reversed rank summation / FP64 intermediate accumulation) and honored explicit non-zero `rtol`/`atol` overrides without forcing the stricter auto-mode anomaly check.
- Prevented norm overflow and non-standard `Infinity`/`NaN` JSON output on huge finite FP32/FP64 values via overflow-safe `_stable_norm()` and `allow_nan=False` sanitization.
- Added localized `underapplied_update_fraction` detection for partially underapplied/half-applied LoRA updates (1–20% at `4 * eps` across FP16/BF16/FP32/FP64).
- Fixed partial tolerance overrides (supplying only `--atol 0` or only `--rtol 0`) so they no longer disable automatic anomaly detection.
- Added a permanent 12-shard LRU eviction and cross-layout merge regression test in `tests/test_runtime.py`.

## 0.1.0a3
- Added tolerance/scale validation, interrupted-response CLI handling, `benchmark.py`, `MANIFEST.in`, and `release_check.py`.

## 0.1.0a2
- Added indexed Safetensors support (`tensor_xray/index.py`).

## 0.1.0a1
- Initial alpha with bounded Safetensors header inspection, linear LoRA shape checking, and `verify_load`/`verify_merge`.
